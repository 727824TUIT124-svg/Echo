"""
Phase 3: Research-Quality AI Validation Script.
Strictly read-only on all original models and datasets.
Outputs:
- experiments/phase3_results.json
- experiments/plots/phase3_rooster_confusion.png
- experiments/plots/phase3_image_site_and_occlusion.png
- experiments/plots/phase3_frog_recording_and_shift.png
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import Normalizer, StandardScaler, normalize
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.ai.explainability import explain_frog_prediction, explain_image_occlusion
from backend.ai.openset import MahalanobisScorer, free_energy, softmax
from backend.models.registry import registry
from backend.services.preprocessing import preprocess_image_bytes

EXP_DIR = ROOT / "experiments"
PLOT_DIR = EXP_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def ece(y_correct: np.ndarray, conf: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if m.any():
            total += (m.sum() / len(y_correct)) * abs(y_correct[m].mean() - conf[m].mean())
    return float(total)


def bootstrap_ci(y_true_bin: np.ndarray, scores: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true_bin)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true_bin[idx]
        if len(np.unique(yb)) < 2:
            continue
        vals.append(float(metric_fn(yb, scores[idx])))
    if not vals:
        return [0.0, 0.0]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def bootstrap_scalar_ci(values: np.ndarray, stat_fn, n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    out = [float(stat_fn(values[rng.integers(0, n, size=n)])) for _ in range(n_boot)]
    lo, hi = np.percentile(out, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def run_audio_validation() -> dict:
    q = np.load(ROOT / "audio_features.npz")
    base = np.load(ROOT / "audio_model.npz")
    cand = np.load(ROOT / "experiments" / "candidates" / "audio_model_candidate_v2.npz")

    X = q["X"].astype(np.float64)
    meta = q["meta"]
    files, y, s, src = meta[:, 0], meta[:, 1], meta[:, 2], meta[:, 3]
    tr, val, test, unk = s == "train", s == "val", s == "test", s == "unknown"
    ev = test | unk
    is_unk = unk[ev]
    test_mask = ~is_unk
    classes = base["classes"].tolist()

    def eval_npz(m, temp: float):
        x_ev = normalize((X[ev] - m["center"]) / m["scale"])
        t0 = time.perf_counter()
        for _ in range(200):
            z = x_ev @ m["W"].T + m["b"]
            p = softmax(z, temperature=temp)
        lat_ms = (time.perf_counter() - t0) * 1000.0 / (200 * len(x_ev))

        pred = np.array(classes)[p.argmax(1)]
        conf = p.max(1)
        floor = float(m["floor"])
        acc = float(accuracy_score(y[test], pred[test_mask]))
        f1 = float(f1_score(y[test], pred[test_mask], average="macro"))
        cal_err = ece((pred[test_mask] == y[test]).astype(float), conf[test_mask])
        ood = 1.0 - conf
        auroc = float(roc_auc_score(is_unk, ood))
        pr_auc = float(average_precision_score(is_unk, ood))
        flag = conf < floor
        return {
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "ece": round(cal_err, 4),
            "temperature": round(temp, 4),
            "floor": round(floor, 4),
            "unknown_recall_tpr": round(float(flag[is_unk].mean()), 4),
            "unknown_flagged": f"{int(flag[is_unk].sum())}/{int(is_unk.sum())}",
            "known_fpr": round(float(flag[test_mask].mean()), 4),
            "known_flagged": f"{int(flag[test_mask].sum())}/{int(test_mask.sum())}",
            "auroc": round(auroc, 4),
            "auroc_95ci": bootstrap_ci(is_unk, ood, roc_auc_score),
            "pr_auc": round(pr_auc, 4),
            "pr_auc_95ci": bootstrap_ci(is_unk, ood, average_precision_score),
            "latency_ms_per_sample": round(lat_ms, 5),
        }

    base_res = eval_npz(base, temp=1.0)
    cand_res = eval_npz(cand, temp=float(cand["temperature"]))

    # 5-fold outer GroupKFold validation across ALL 160 known clips (folds 1..5)
    known_all = tr | val | test
    folds = np.array([f.split("-")[0] for f in files[known_all]])
    Xk, yk = X[known_all], y[known_all]
    gkf = GroupKFold(n_splits=5)
    fold_stats = []
    for tr_i, te_i in gkf.split(Xk, yk, groups=folds):
        ctr = Xk[tr_i].mean(0)
        xt = normalize(Xk[tr_i] - ctr)
        xe = normalize(Xk[te_i] - ctr)
        clf = LogisticRegression(C=10, class_weight="balanced", max_iter=1000).fit(xt, yk[tr_i])
        pr = clf.predict(xe)
        pb = clf.predict_proba(xe).max(1)
        # Also test q20 floor from train folds' nested approx
        fold_stats.append(
            {
                "held_out_fold": str(sorted(set(folds[te_i]))[0]),
                "accuracy": round(float(accuracy_score(yk[te_i], pr)), 4),
                "macro_f1": round(float(f1_score(yk[te_i], pr, average="macro")), 4),
                "ece": round(ece((pr == yk[te_i]).astype(float), pb), 4),
            }
        )

    # Rooster confusion embedding geometry analysis
    x_tr = normalize((X[tr] - base["center"]) / base["scale"])
    x_unk = normalize((X[unk] - base["center"]) / base["scale"])
    centroids = base["centroids"]
    # Mean cosine similarity of cat & crow vs all 8 known centroids
    sim_matrix = {}
    for ucls in ("cat", "crow"):
        um = y[unk] == ucls
        sims = x_unk[um] @ centroids.T
        sim_matrix[ucls] = {classes[j]: round(float(sims[:, j].mean()), 4) for j in range(len(classes))}

    # Mean cosine similarity among known classes themselves (intra-class spread)
    intra_sim = {}
    for j, c in enumerate(classes):
        cm = y[tr] == c
        intra_sim[c] = round(float((x_tr[cm] @ centroids[j]).mean()), 4)

    # Nearest training clips for the 7 rooster-confused unknown clips
    confused_files = [
        "2-110010-A-5.wav",
        "2-110011-A-5.wav",
        "3-121348-A-9.wav",
        "3-124925-A-9.wav",
        "4-120160-A-5.wav",
        "4-136381-A-9.wav",
        "5-177614-A-5.wav",
    ]
    neighbor_details = []
    tr_files = files[tr]
    tr_labels = y[tr]
    for fn in confused_files:
        idx = int(np.where(files == fn)[0][0])
        vec = normalize(((X[idx] - base["center"]) / base["scale"])[None])[0]
        sims = x_tr @ vec
        top3 = np.argsort(sims)[::-1][:3]
        neighbor_details.append(
            {
                "file": fn,
                "truth": str(y[idx]),
                "cosine_to_rooster_centroid": round(float(vec @ centroids[classes.index("rooster")]), 4),
                "top3_train_neighbors": [
                    {"file": str(tr_files[j]), "label": str(tr_labels[j]), "cosine_sim": round(float(sims[j]), 4)}
                    for j in top3
                ],
            }
        )

    # Also compute mean similarity of each confused clip to rooster vs other centroids
    conf_rooster_gap = float(
        np.mean(
            [
                (d["cosine_to_rooster_centroid"] - max(v for k, v in sim_matrix[d["truth"]].items() if k != "rooster"))
                for d in neighbor_details
            ]
        )
    )

    return {
        "baseline_vs_candidate_held_out": {"baseline": base_res, "candidate_v2": cand_res},
        "outer_5fold_known_cv": {
            "folds": fold_stats,
            "mean_macro_f1": round(float(np.mean([f["macro_f1"] for f in fold_stats])), 4),
            "std_macro_f1": round(float(np.std([f["macro_f1"] for f in fold_stats])), 4),
            "mean_ece": round(float(np.mean([f["ece"] for f in fold_stats])), 4),
        },
        "rooster_confusion_analysis": {
            "unknown_to_known_centroid_mean_cosine": sim_matrix,
            "known_train_intra_class_cosine": intra_sim,
            "confused_clips_nearest_neighbors": neighbor_details,
            "mean_cosine_gap_above_2nd_class": round(conf_rooster_gap, 4),
        },
    }


def run_image_validation() -> dict:
    q = np.load(ROOT / "image_features.npz")
    orig = np.load(ROOT / "image_model.npz")
    X = q["X"].astype(np.float64)
    meta = q["meta"]
    y, s, seq, site = meta[:, 1], meta[:, 2], meta[:, 3], meta[:, 4]
    tr, val, proxy, test, unk = s == "train", s == "val", s == "proxy", s == "test", s == "unknown"
    ev = test | unk
    is_unk = unk[ev]
    test_mask = ~is_unk
    classes = orig["classes"].tolist()

    # 1. Per-species drop: leaked original split vs site-disjoint 5-fold CV
    x_ev_orig = normalize((X[ev] - orig["center"]) / orig["scale"])
    pred_orig_test = np.array(classes)[softmax(x_ev_orig[test_mask] @ orig["W"].T + orig["b"]).argmax(1)]
    orig_per_cls = {
        c: round(float(f1_score(y[test] == c, pred_orig_test == c, zero_division=0)), 4) for c in classes
    }

    known_all = tr | val | test
    Xk, yk, sitek = X[known_all], y[known_all], site[known_all]
    gkf = GroupKFold(n_splits=5)

    # Feature normalization comparison on site-disjoint CV
    norm_cmp = {}
    for name, pipe_fn in [
        ("raw_no_norm", lambda: LogisticRegression(C=10, class_weight="balanced", max_iter=1000)),
        ("l2_only", lambda: make_pipeline(Normalizer(), LogisticRegression(C=10, class_weight="balanced", max_iter=1000))),
        ("centered_l2_orig", lambda: make_pipeline(StandardScaler(with_std=False), Normalizer(), LogisticRegression(C=10, class_weight="balanced", max_iter=1000))),
        ("zscore_l2", lambda: make_pipeline(StandardScaler(), Normalizer(), LogisticRegression(C=10, class_weight="balanced", max_iter=1000))),
        ("zscore_only", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000))),
    ]:
        preds, trues, sites_eval = [], [], []
        for tr_i, te_i in gkf.split(Xk, yk, groups=sitek):
            clf = pipe_fn().fit(Xk[tr_i], yk[tr_i])
            preds.extend(clf.predict(Xk[te_i]))
            trues.extend(yk[te_i])
            sites_eval.extend(sitek[te_i])
        norm_cmp[name] = {
            "macro_f1": round(float(f1_score(trues, preds, average="macro")), 4),
            "accuracy": round(float(accuracy_score(trues, preds)), 4),
        }
        if name == "centered_l2_orig":
            sd_preds = np.array(preds)
            sd_trues = np.array(trues)
            sd_sites = np.array(sites_eval)

    sd_per_cls = {c: round(float(f1_score(sd_trues == c, sd_preds == c, zero_division=0)), 4) for c in classes}
    species_drop = {
        c: {"leaked_split_f1": orig_per_cls[c], "site_disjoint_cv_f1": sd_per_cls[c], "drop": round(sd_per_cls[c] - orig_per_cls[c], 4)}
        for c in classes
    }

    # Per-site accuracy for sites with >= 3 known images
    site_perf = {}
    for st in sorted(set(sd_sites)):
        m = sd_sites == st
        if m.sum() >= 3:
            site_perf[str(st)] = {"n": int(m.sum()), "accuracy": round(float((sd_preds[m] == sd_trues[m]).mean()), 4)}

    # Bootstrap 95% CIs for image OOD scorers
    x_tr = normalize((X[tr] - orig["center"]) / orig["scale"])
    z_ev = x_ev_orig @ orig["W"].T + orig["b"]
    p_ev = softmax(z_ev)
    msp_ood = 1.0 - p_ev.max(1)
    cos_ood = 1.0 - (x_ev_orig @ orig["centroids"].T).max(1)
    en_ood = free_energy(z_ev)
    mah = MahalanobisScorer().fit(x_tr, y[tr])
    mah_ood = mah.min_distance(x_ev_orig)

    ood_ci = {}
    for name, sc in [("msp", msp_ood), ("mahalanobis", mah_ood), ("energy", en_ood), ("cosine", cos_ood)]:
        ood_ci[name] = {
            "auroc": round(float(roc_auc_score(is_unk, sc)), 4),
            "auroc_95ci": bootstrap_ci(is_unk, sc, roc_auc_score),
            "pr_auc": round(float(average_precision_score(is_unk, sc)), 4),
            "pr_auc_95ci": bootstrap_ci(is_unk, sc, average_precision_score),
        }

    # Real DINOv2 4x4 patch-occlusion explainability + flip-consistency test
    bobcat_path = ROOT / "frontend" / "public" / "assets" / "camera-trap-bobcat.jpg"
    xai_result = None
    if bobcat_path.exists() and (ROOT / "dino.onnx").exists():
        raw_bytes = bobcat_path.read_bytes()
        tensor, _ = preprocess_image_bytes(raw_bytes)
        img_params = registry.get_classifier("image")
        run_fn = lambda t: registry.run_encoder("image", None, {"pixel_values": t})
        occ_orig = explain_image_occlusion(tensor, img_params, run_fn, grid_size=4)
        # Flip image horizontally and verify spatial heatmap mirrors consistently (Spearman/Pearson correlation)
        flipped_tensor = tensor[:, :, :, ::-1].copy()
        occ_flip = explain_image_occlusion(flipped_tensor, img_params, run_fn, grid_size=4)
        h1 = np.array(occ_orig["raw_drop_matrix"]).ravel()
        h2_mirrored = np.array(occ_flip["raw_drop_matrix"])[:, ::-1].ravel()
        corr = float(np.corrcoef(h1, h2_mirrored)[0, 1]) if np.std(h1) > 1e-9 and np.std(h2_mirrored) > 1e-9 else 0.0
        xai_result = {
            "sample": "camera-trap-bobcat.jpg",
            "predicted_class": occ_orig["predicted_class"],
            "baseline_confidence": occ_orig["baseline_confidence"],
            "most_influential_patch": occ_orig["most_influential_patch"],
            "max_probability_drop": occ_orig["max_probability_drop"],
            "horizontal_flip_consistency_r": round(corr, 4),
            "raw_drop_matrix": occ_orig["raw_drop_matrix"],
            "normalized_heatmap": occ_orig["normalized_heatmap"],
        }

    return {
        "species_f1_drop_leaked_vs_site_disjoint": species_drop,
        "normalization_site_disjoint_cv": norm_cmp,
        "per_site_accuracy_n_ge_3": site_perf,
        "ood_bootstrap_95ci": ood_ci,
        "occlusion_explainability_and_consistency": xai_result,
    }


def _genus(species: str) -> str:
    for prefix in ("Adenomera", "Ameerega", "Hypsiboas", "Hyla", "Leptodactylus", "Rhinella", "Osteocephalus", "Scinax"):
        if species.startswith(prefix):
            return prefix
    return species


def run_frog_validation() -> dict:
    q = np.load(ROOT / "frog_features.npz")
    orig = np.load(ROOT / "frog_model.npz")
    svc_bundle = joblib.load(ROOT / "experiments" / "candidates" / "frog_candidate_v2.joblib")
    svc_est = svc_bundle["estimator"]

    X = q["X"].astype(np.float64)
    meta = q["meta"]
    y, s, rec = meta[:, 1], meta[:, 2], meta[:, 3]
    tr, val, test, unk = s == "train", s == "val", s == "test", s == "unknown"
    classes = orig["classes"].tolist()

    # 1. Recording-level evaluation (EACH RecordID = 1 independent unit!)
    def eval_recording_level(predict_proba_fn, mask):
        recs = sorted(set(rec[mask]))
        rec_true, rec_pred, rec_conf = [], [], []
        for r in recs:
            rm = mask & (rec == r)
            probs = predict_proba_fn(X[rm]).mean(axis=0)
            rec_true.append(str(y[rm][0]))
            rec_pred.append(classes[int(np.argmax(probs))])
            rec_conf.append(float(np.max(probs)))
        acc = float(accuracy_score(rec_true, rec_pred))
        # Genus-level accuracy
        g_true = [_genus(v) for v in rec_true]
        g_pred = [_genus(v) for v in rec_pred]
        g_acc = float(accuracy_score(g_true, g_pred))
        return {
            "n_recordings": len(recs),
            "recording_species_accuracy": round(acc, 4),
            "recording_species_correct": f"{int(sum(a==b for a,b in zip(rec_true, rec_pred)))}/{len(recs)}",
            "recording_genus_accuracy": round(g_acc, 4),
            "per_recording": [
                {"record_id": r, "truth": t, "pred": p, "mean_conf": round(c, 4)}
                for r, t, p, c in zip(recs, rec_true, rec_pred, rec_conf)
            ],
        }

    orig_pp = lambda x: softmax(normalize((x - orig["center"]) / orig["scale"]) @ orig["W"].T + orig["b"])
    svc_pp = lambda x: svc_est.predict_proba(x)

    rec_orig = eval_recording_level(orig_pp, test)
    rec_svc = eval_recording_level(svc_pp, test)

    # Genus-level syllable F1 on test
    p_orig_test = np.array(classes)[orig_pp(X[test]).argmax(1)]
    p_svc_test = svc_est.predict(X[test])
    g_true_s = np.array([_genus(v) for v in y[test]])
    g_orig_s = np.array([_genus(v) for v in p_orig_test])
    g_svc_s = np.array([_genus(v) for v in p_svc_test])

    # 2. Session-level distribution shift (centroid distance train vs test per species)
    scaler = StandardScaler().fit(X[tr])
    xs = scaler.transform(X)
    session_shift = {}
    for c in classes:
        mtr = tr & (y == c)
        mte = test & (y == c)
        if mtr.any() and mte.any():
            mu_tr = xs[mtr].mean(0)
            mu_te = xs[mte].mean(0)
            l2 = float(np.linalg.norm(mu_tr - mu_te))
            cos_d = float(1.0 - (mu_tr @ mu_te) / (np.linalg.norm(mu_tr) * np.linalg.norm(mu_te) + 1e-12))
            session_shift[c] = {
                "train_n": int(mtr.sum()),
                "test_n": int(mte.sum()),
                "centroid_l2_shift": round(l2, 4),
                "centroid_cosine_shift": round(cos_d, 4),
            }

    # 3. Independent Leave-One-Species-Out (LOSO) validation of Mahalanobis OOD on known data ONLY!
    dev = tr | val
    loso_results = []
    for held_cls in classes:
        fit_m = dev & (y != held_cls)
        ev_m = dev & (y == held_cls)
        val_m = val & (y != held_cls)
        sc = StandardScaler().fit(X[fit_m])
        mah = MahalanobisScorer().fit(sc.transform(X[fit_m]), y[fit_m])
        # Build binary OOD set: held_cls vs other val rows
        eval_x = np.vstack([sc.transform(X[ev_m]), sc.transform(X[val_m])])
        eval_u = np.concatenate([np.ones(int(ev_m.sum()), dtype=bool), np.zeros(int(val_m.sum()), dtype=bool)])
        d_mah = mah.min_distance(eval_x)
        # Also compare cosine distance on same split
        mu_cls = np.stack([normalize(sc.transform(X[fit_m]))[y[fit_m] == c].mean(0) for c in sorted(set(y[fit_m]))])
        mu_cls = normalize(mu_cls)
        d_cos = 1.0 - (normalize(eval_x) @ mu_cls.T).max(1)
        loso_results.append(
            {
                "held_out_species": held_cls,
                "n_held_out_syllables": int(ev_m.sum()),
                "mahalanobis_auroc": round(float(roc_auc_score(eval_u, d_mah)), 4),
                "cosine_auroc": round(float(roc_auc_score(eval_u, d_cos)), 4),
            }
        )

    # Bootstrap CI on actual held-out unknown split (262 vs 1327)
    mah_full = MahalanobisScorer().fit(xs[tr], y[tr])
    ev = test | unk
    is_unk = unk[ev]
    d_mah_ev = mah_full.min_distance(xs[ev])
    msp_ev = 1.0 - orig_pp(X[ev]).max(1)

    # Real linear feature attribution example on first test row
    sample_idx = int(np.where(test)[0][0])
    xai_frog = explain_frog_prediction(registry.get_classifier("frog"), X[sample_idx].tolist(), top_k=6)
    xai_frog["truth"] = str(y[sample_idx])

    return {
        "recording_level_test_eval": {
            "original_logreg": rec_orig,
            "candidate_svc_rbf": rec_svc,
        },
        "genus_level_syllable_eval": {
            "original_macro_f1": round(float(f1_score(g_true_s, g_orig_s, average="macro")), 4),
            "original_accuracy": round(float(accuracy_score(g_true_s, g_orig_s)), 4),
            "svc_macro_f1": round(float(f1_score(g_true_s, g_svc_s, average="macro")), 4),
            "svc_accuracy": round(float(accuracy_score(g_true_s, g_svc_s)), 4),
        },
        "session_distribution_shift_train_to_test": session_shift,
        "independent_loso_mahalanobis_validation": {
            "per_species": loso_results,
            "mean_mahalanobis_auroc": round(float(np.mean([r["mahalanobis_auroc"] for r in loso_results])), 4),
            "mean_cosine_auroc": round(float(np.mean([r["cosine_auroc"] for r in loso_results])), 4),
        },
        "held_out_ood_bootstrap_95ci": {
            "mahalanobis": {
                "auroc": round(float(roc_auc_score(is_unk, d_mah_ev)), 4),
                "auroc_95ci": bootstrap_ci(is_unk, d_mah_ev, roc_auc_score),
                "pr_auc": round(float(average_precision_score(is_unk, d_mah_ev)), 4),
                "pr_auc_95ci": bootstrap_ci(is_unk, d_mah_ev, average_precision_score),
            },
            "original_msp": {
                "auroc": round(float(roc_auc_score(is_unk, msp_ev)), 4),
                "auroc_95ci": bootstrap_ci(is_unk, msp_ev, roc_auc_score),
                "pr_auc": round(float(average_precision_score(is_unk, msp_ev)), 4),
                "pr_auc_95ci": bootstrap_ci(is_unk, msp_ev, average_precision_score),
            },
        },
        "sample_explanation": xai_frog,
    }


def make_phase3_plots(audio: dict, image: dict, frog: dict):
    plt.rcParams.update({
        "figure.facecolor": "#06100d",
        "axes.facecolor": "#091612",
        "axes.edgecolor": "#2e5e4b",
        "text.color": "#e8f3ec",
        "axes.labelcolor": "#b7d3c6",
        "xtick.color": "#9bb5a9",
        "ytick.color": "#9bb5a9",
    })

    # 1. Rooster confusion heatmap (cat & crow cosine similarity to 8 known centroids)
    sim = audio["rooster_confusion_analysis"]["unknown_to_known_centroid_mean_cosine"]
    cols = list(sim["cat"].keys())
    mat = np.array([[sim["cat"][c] for c in cols], [sim["crow"][c] for c in cols]])
    fig, ax = plt.subplots(figsize=(9.6, 3.3))
    im = ax.imshow(mat, cmap="YlGn", aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=25, ha="right")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["cat (held-out)", "crow (held-out)"])
    for r in range(2):
        for c in range(len(cols)):
            ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", color="#04130d" if mat[r, c] > 0.35 else "#e8f3ec", fontsize=9)
    ax.set_title("YAMNet Mean Cosine Similarity: Held-Out Unknowns vs Known Class Centroids", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.82)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase3_rooster_confusion.png", dpi=150)
    plt.close(fig)

    # 2. Image species drop + DINOv2 4x4 patch occlusion heatmap
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    sp = image["species_f1_drop_leaked_vs_site_disjoint"]
    names = list(sp.keys())
    x = np.arange(len(names))
    axes[0].bar(x - 0.18, [sp[n]["leaked_split_f1"] for n in names], width=0.35, color="#f3b562", label="Original (site overlap)")
    axes[0].bar(x + 0.18, [sp[n]["site_disjoint_cv_f1"] for n in names], width=0.35, color="#4de09d", label="Site-disjoint 5-fold CV")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("F1 Score")
    axes[0].set_title("Image Species F1 Drop (Site Leakage Audit)", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.14)

    if image["occlusion_explainability_and_consistency"]:
        hm = np.array(image["occlusion_explainability_and_consistency"]["normalized_heatmap"])
        im2 = axes[1].imshow(hm, cmap="magma", vmin=0, vmax=1)
        for r in range(hm.shape[0]):
            for c in range(hm.shape[1]):
                axes[1].text(c, r, f"{hm[r, c]:.2f}", ha="center", va="center", color="#eef6f1" if hm[r, c] < 0.7 else "#04130d", fontsize=8)
        axes[1].set_title(
            f"DINOv2 4×4 Occlusion Map (flip r={image['occlusion_explainability_and_consistency']['horizontal_flip_consistency_r']})",
            fontsize=10.5,
        )
        fig.colorbar(im2, ax=axes[1], shrink=0.82)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase3_image_site_and_occlusion.png", dpi=150)
    plt.close(fig)

    # 3. Frog session shift + LOSO Mahalanobis vs Cosine AUROC
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    sh = frog["session_distribution_shift_train_to_test"]
    snames = list(sh.keys())
    short = [n[:12] for n in snames]
    axes[0].barh(short, [sh[n]["centroid_l2_shift"] for n in snames], color="#f3b562")
    axes[0].set_xlabel("Standardized Centroid L2 Shift (train → test)")
    axes[0].set_title("Frog Session-Level Distribution Shift", fontsize=11)
    axes[0].grid(axis="x", alpha=0.14)

    loso = frog["independent_loso_mahalanobis_validation"]["per_species"]
    ls = [r["held_out_species"][:12] for r in loso]
    lx = np.arange(len(ls))
    axes[1].bar(lx - 0.18, [r["cosine_auroc"] for r in loso], width=0.35, color="#63d3f2", label="Cosine Distance")
    axes[1].bar(lx + 0.18, [r["mahalanobis_auroc"] for r in loso], width=0.35, color="#4de09d", label="Mahalanobis (LW)")
    axes[1].set_xticks(lx)
    axes[1].set_xticklabels(ls, rotation=28, ha="right")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("OOD AUROC")
    axes[1].set_title("Frog Leave-One-Species-Out OOD Validation", fontsize=11)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.14)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase3_frog_recording_and_shift.png", dpi=150)
    plt.close(fig)


def main():
    audio = run_audio_validation()
    image = run_image_validation()
    frog = run_frog_validation()
    make_phase3_plots(audio, image, frog)
    out = {"audio": audio, "image": image, "frog": frog}
    (EXP_DIR / "phase3_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("PHASE 3 COMPLETE -> experiments/phase3_results.json")


if __name__ == "__main__":
    main()
