"""
Phase 2: Reproducible scientific evaluation & model improvement experiments.
Strictly read-only with respect to original `*_model.npz`, `*_features.npz`,
`*_metrics.json`, `*_predictions.csv`, and `*_clusters.csv`.
Saves candidate artifacts and plots under `experiments/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.covariance import LedoitWolf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, PowerTransformer, RobustScaler, StandardScaler, normalize
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments"
CAND_DIR = EXP_DIR / "candidates"
PLOT_DIR = EXP_DIR / "plots"
CAND_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def ece_score(y_true_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_bin)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if mask.any():
            acc = y_true_bin[mask].mean()
            conf = probs[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
    """Grid-search scalar temperature T minimizing NLL on validation logits only."""
    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.25, 4.0, 61):
        scaled = logits / t
        p = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def energy_score(logits: np.ndarray, t: float = 1.0) -> np.ndarray:
    """Negative free energy (higher = more unfamiliar)."""
    scaled = logits / t
    m = scaled.max(axis=1)
    return -t * (m + np.log(np.sum(np.exp(scaled - m[:, None]), axis=1)))


def mahalanobis_min_dist(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray) -> np.ndarray:
    """Shared regularized covariance (LedoitWolf) Mahalanobis distance to nearest class mean."""
    classes = np.unique(y_tr)
    means = np.stack([x_tr[y_tr == c].mean(axis=0) for c in classes])
    centered = np.vstack([x_tr[y_tr == c] - means[i] for i, c in enumerate(classes)])
    lw = LedoitWolf().fit(centered)
    prec = lw.precision_
    dists = np.zeros((len(x_ev), len(classes)), dtype=np.float64)
    for i, mu in enumerate(means):
        diff = x_ev - mu
        dists[:, i] = np.sqrt(np.maximum(0.0, np.sum((diff @ prec) * diff, axis=1)))
    return dists.min(axis=1)


def eval_ood(scores_unk: np.ndarray, is_unk: np.ndarray, thr: float | None = None) -> dict:
    """scores_unk: higher means MORE unfamiliar."""
    auroc = float(roc_auc_score(is_unk, scores_unk))
    pr_auc = float(average_precision_score(is_unk, scores_unk))
    out = {"auroc": round(auroc, 4), "pr_auc": round(pr_auc, 4)}
    if thr is not None:
        pred_u = scores_unk > thr
        tp = int(np.sum(pred_u & is_unk))
        fp = int(np.sum(pred_u & ~is_unk))
        fn = int(np.sum(~pred_u & is_unk))
        tn = int(np.sum(~pred_u & ~is_unk))
        tpr = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        out.update(
            {
                "threshold": round(float(thr), 4),
                "unknown_tpr": round(tpr, 4),
                "known_fpr": round(fpr, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    return out


def plot_reliability(ax, probs: np.ndarray, correct: np.ndarray, label: str, color: str):
    bins = np.linspace(0.0, 1.0, 6)
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if m.any():
            xs.append(probs[m].mean())
            ys.append(correct[m].mean())
    ax.plot(xs, ys, marker="o", linewidth=2, label=label, color=color)


def experiment_image() -> dict:
    q = np.load(ROOT / "image_features.npz")
    orig_m = np.load(ROOT / "image_model.npz")
    X = q["X"].astype(np.float64)
    meta = q["meta"]
    y, s, seq, site = meta[:, 1], meta[:, 2], meta[:, 3], meta[:, 4]

    tr, val, proxy, test, unk = s == "train", s == "val", s == "proxy", s == "test", s == "unknown"
    ev = test | unk
    is_unk = unk[ev]
    known_classes = orig_m["classes"].tolist()
    c2i = {c: i for i, c in enumerate(known_classes)}

    # 1. Original baseline
    center = orig_m["center"]
    scale = orig_m["scale"]
    x_tr = normalize((X[tr] - center) / scale)
    x_val = normalize((X[val] - center) / scale)
    x_prx = normalize((X[proxy] - center) / scale)
    x_ev = normalize((X[ev] - center) / scale)

    logits_val = x_val @ orig_m["W"].T + orig_m["b"]
    logits_prx = x_prx @ orig_m["W"].T + orig_m["b"]
    logits_ev = x_ev @ orig_m["W"].T + orig_m["b"]
    probs_val = softmax(logits_val)
    probs_prx = softmax(logits_prx)
    probs_ev = softmax(logits_ev)

    pred_ev = np.array(known_classes)[probs_ev.argmax(axis=1)]
    test_mask = ~is_unk
    base_f1 = float(f1_score(y[test], pred_ev[test_mask], average="macro"))
    base_acc = float(accuracy_score(y[test], pred_ev[test_mask]))
    base_ece = ece_score((pred_ev[test_mask] == y[test]).astype(float), probs_ev[test_mask].max(axis=1))
    base_nll = float(log_loss([c2i[v] for v in y[test]], probs_ev[test_mask], labels=list(range(len(known_classes)))))

    # Temperature scaling fit on val ONLY
    y_val_idx = np.array([c2i[v] for v in y[val]])
    temp = fit_temperature(logits_val, y_val_idx)
    probs_ev_t = softmax(logits_ev / temp)
    probs_val_t = softmax(logits_val / temp)
    t_ece = ece_score((pred_ev[test_mask] == y[test]).astype(float), probs_ev_t[test_mask].max(axis=1))
    t_nll = float(log_loss([c2i[v] for v in y[test]], probs_ev_t[test_mask], labels=list(range(len(known_classes)))))

    # Compare OOD scorers using proxy+val calibration (NO test peeking!)
    cal_unk = np.concatenate([np.zeros(val.sum(), dtype=bool), np.ones(proxy.sum(), dtype=bool)])
    cal_msp = 1.0 - np.concatenate([probs_val.max(axis=1), probs_prx.max(axis=1)])
    ev_msp = 1.0 - probs_ev.max(axis=1)

    # Energy score (higher = more unfamiliar)
    cal_energy = energy_score(np.vstack([logits_val, logits_prx]), t=1.0)
    ev_energy = energy_score(logits_ev, t=1.0)

    # Cosine centroid distance
    centroids = orig_m["centroids"]
    cal_cos = np.concatenate([1 - (x_val @ centroids.T).max(axis=1), 1 - (x_prx @ centroids.T).max(axis=1)])
    ev_cos = 1 - (x_ev @ centroids.T).max(axis=1)

    # Ledoit-Wolf Mahalanobis distance (fit on x_tr only)
    cal_mah = np.concatenate([mahalanobis_min_dist(x_tr, y[tr], x_val), mahalanobis_min_dist(x_tr, y[tr], x_prx)])
    ev_mah = mahalanobis_min_dist(x_tr, y[tr], x_ev)

    # Target low-FPR calibration on val+proxy: cap proxy-val FPR <= 0.15 or max J
    def best_thr_capped_fpr(scores_cal, labels_cal, max_fpr=0.20):
        fpr, tpr, thr = roc_curve(labels_cal, scores_cal)
        valid = fpr <= max_fpr
        if not valid.any():
            return float(np.quantile(scores_cal[~labels_cal], 0.90))
        j_vals = tpr[valid] - fpr[valid]
        return float(thr[valid][np.argmax(j_vals)])

    ood_methods = {
        "msp_original_floor": eval_ood(ev_msp, is_unk, 1.0 - float(orig_m["floor"])),
        "msp_fpr20_cap_on_cal": eval_ood(ev_msp, is_unk, best_thr_capped_fpr(cal_msp, cal_unk, 0.20)),
        "energy_fpr20_cap_on_cal": eval_ood(ev_energy, is_unk, best_thr_capped_fpr(cal_energy, cal_unk, 0.20)),
        "cosine_q90_val": eval_ood(ev_cos, is_unk, float(np.quantile(cal_cos[~cal_unk], 0.90))),
        "mahalanobis_fpr20_cap_on_cal": eval_ood(ev_mah, is_unk, best_thr_capped_fpr(cal_mah, cal_unk, 0.20)),
        "mahalanobis_q90_val": eval_ood(ev_mah, is_unk, float(np.quantile(cal_mah[~cal_unk], 0.90))),
    }

    # Class-specific thresholds (per-class q10 from val, note tiny n=4/class!)
    class_floors = {}
    for ci, cname in enumerate(known_classes):
        cmask = y[val] == cname
        class_floors[cname] = float(np.quantile(probs_val[cmask].max(axis=1), 0.10)) if cmask.any() else float(orig_m["floor"])
    ev_cls_pred = np.array(known_classes)[probs_ev.argmax(axis=1)]
    ev_cls_flag = np.array([probs_ev[i].max() < class_floors[ev_cls_pred[i]] for i in range(len(ev_cls_pred))])
    ood_methods["class_specific_q10_val"] = {
        "unknown_tpr": round(float(ev_cls_flag[is_unk].mean()), 4),
        "known_fpr": round(float(ev_cls_flag[test_mask].mean()), 4),
        "note": "Only 4 val images per class; high variance.",
        "floors": {k: round(v, 4) for k, v in class_floors.items()},
    }

    # SITE-DISJOINT GroupKFold CV on known data (train+val+test = 80 images across camera sites!)
    known_mask_all = tr | val | test
    Xk, yk, sitek = X[known_mask_all], y[known_mask_all], site[known_mask_all]
    gkf = GroupKFold(n_splits=5)
    cv_results = {}
    for name, clf_fn in [
        ("LogReg_C1", lambda: make_pipeline(StandardScaler(), Normalizer(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000))),
        ("LogReg_C10_orig_like", lambda: make_pipeline(StandardScaler(with_std=False), Normalizer(), LogisticRegression(C=10, class_weight="balanced", max_iter=1000))),
        ("LogReg_C0.5_l2", lambda: make_pipeline(StandardScaler(with_std=False), Normalizer(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))),
        ("LogReg_C2_l2", lambda: make_pipeline(StandardScaler(with_std=False), Normalizer(), LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000))),
        ("LDA_shrinkage", lambda: make_pipeline(StandardScaler(with_std=False), Normalizer(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
        ("SVC_linear_C1", lambda: make_pipeline(StandardScaler(with_std=False), Normalizer(), SVC(C=1.0, kernel="linear", class_weight="balanced"))),
        ("SVC_rbf_C2", lambda: make_pipeline(StandardScaler(with_std=False), Normalizer(), SVC(C=2.0, kernel="rbf", class_weight="balanced"))),
    ]:
        preds, trues = [], []
        for tr_i, te_i in gkf.split(Xk, yk, groups=sitek):
            clf = clf_fn()
            clf.fit(Xk[tr_i], yk[tr_i])
            preds.extend(clf.predict(Xk[te_i]))
            trues.extend(yk[te_i])
        cv_results[name] = {
            "site_disjoint_macro_f1": round(float(f1_score(trues, preds, average="macro")), 4),
            "site_disjoint_accuracy": round(float(accuracy_score(trues, preds)), 4),
        }

    # Check best held-out C on train+val -> test (using val to select, NOT test!)
    best_c_val, best_c_score = 10.0, -1.0
    for c_val in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0]:
        clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000).fit(x_tr, y[tr])
        vf1 = float(f1_score(y[val], clf.predict(x_val), average="macro"))
        if vf1 > best_c_score:
            best_c_score, best_c_val = vf1, c_val

    # Fit candidate with best_c_val on train (NOT touching test)
    cand_clf = LogisticRegression(C=best_c_val, class_weight="balanced", max_iter=1000).fit(x_tr, y[tr])
    cand_pred_test = cand_clf.predict(x_ev[test_mask])
    cand_f1 = float(f1_score(y[test], cand_pred_test, average="macro"))
    cand_probs_ev = cand_clf.predict_proba(x_ev)
    cand_probs_cal = np.vstack([cand_clf.predict_proba(x_val), cand_clf.predict_proba(x_prx)])
    cand_thr = best_thr_capped_fpr(1.0 - cand_probs_cal.max(axis=1), cal_unk, 0.20)
    cand_ood = eval_ood(1.0 - cand_probs_ev.max(axis=1), is_unk, cand_thr)

    # Save candidate image model (separate file!)
    cand_path = CAND_DIR / "image_model_candidate_v2.npz"
    centroids_c = normalize([x_tr[y[tr] == c].mean(0) for c in cand_clf.classes_])
    np.savez_compressed(
        cand_path,
        classes=cand_clf.classes_,
        center=center,
        scale=scale,
        W=cand_clf.coef_,
        b=cand_clf.intercept_,
        centroids=centroids_c,
        floor=np.array(1.0 - cand_thr),
        threshold=orig_m["threshold"],
        margin=orig_m["margin"],
        temperature=np.array(temp),
        selected_C=np.array(best_c_val),
    )

    return {
        "original_held_out": {
            "closed_macro_f1": round(base_f1, 4),
            "closed_accuracy": round(base_acc, 4),
            "ece": round(base_ece, 4),
            "nll": round(base_nll, 4),
            "confusion_matrix": confusion_matrix(y[test], pred_ev[test_mask], labels=known_classes).tolist(),
        },
        "temperature_scaling": {
            "val_optimal_T": round(temp, 4),
            "test_ece": round(t_ece, 4),
            "test_nll": round(t_nll, 4),
        },
        "ood_scorer_comparison": ood_methods,
        "site_disjoint_5fold_cv_on_80_known": cv_results,
        "selected_candidate": {
            "path": str(cand_path.relative_to(ROOT)),
            "selected_C_from_val": best_c_val,
            "val_macro_f1": round(best_c_score, 4),
            "held_out_macro_f1": round(cand_f1, 4),
            "held_out_ood_fpr20_cap": cand_ood,
        },
        "_plot": {
            "orig_probs": probs_ev[test_mask].max(axis=1),
            "orig_correct": (pred_ev[test_mask] == y[test]).astype(float),
            "temp_probs": probs_ev_t[test_mask].max(axis=1),
            "temp_correct": (pred_ev[test_mask] == y[test]).astype(float),
            "ood_curves": {"MSP": ev_msp, "Energy": ev_energy, "Cosine": ev_cos, "Mahalanobis": ev_mah},
            "is_unk": is_unk,
        },
    }


def experiment_frog() -> dict:
    q = np.load(ROOT / "frog_features.npz")
    orig_m = np.load(ROOT / "frog_model.npz")
    X = q["X"].astype(np.float64)
    meta = q["meta"]
    y, s, rec = meta[:, 1], meta[:, 2], meta[:, 3]
    tr, val, test, unk = s == "train", s == "val", s == "test", s == "unknown"
    ev = test | unk
    is_unk = unk[ev]
    test_mask = ~is_unk
    known_classes = orig_m["classes"].tolist()
    c2i = {c: i for i, c in enumerate(known_classes)}

    # 1. Original baseline
    x_tr_o = normalize((X[tr] - orig_m["center"]) / orig_m["scale"])
    x_val_o = normalize((X[val] - orig_m["center"]) / orig_m["scale"])
    x_ev_o = normalize((X[ev] - orig_m["center"]) / orig_m["scale"])
    logits_val_o = x_val_o @ orig_m["W"].T + orig_m["b"]
    logits_ev_o = x_ev_o @ orig_m["W"].T + orig_m["b"]
    probs_ev_o = softmax(logits_ev_o)
    pred_ev_o = np.array(known_classes)[probs_ev_o.argmax(axis=1)]
    base_f1 = float(f1_score(y[test], pred_ev_o[test_mask], average="macro"))
    base_acc = float(accuracy_score(y[test], pred_ev_o[test_mask]))
    base_ece = ece_score((pred_ev_o[test_mask] == y[test]).astype(float), probs_ev_o[test_mask].max(axis=1))
    temp_o = fit_temperature(logits_val_o, np.array([c2i[v] for v in y[val]]))

    # 2. Internal GroupKFold CV on known train+val (by RecordID — NO leakage!)
    known_dev = tr | val
    X_dev, y_dev, rec_dev = X[known_dev], y[known_dev], rec[known_dev]
    gkf = GroupKFold(n_splits=5)

    models = {
        "LogReg_StandardL2_balanced_C10_orig": lambda: make_pipeline(StandardScaler(), Normalizer(), LogisticRegression(C=10, class_weight="balanced", max_iter=1500)),
        "LogReg_Standard_balanced_C1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1500)),
        "LogReg_Standard_unweighted_C1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1500)),
        "LogReg_Robust_unweighted_C1": lambda: make_pipeline(RobustScaler(), LogisticRegression(C=1.0, max_iter=1500)),
        "LogReg_Power_unweighted_C1": lambda: make_pipeline(PowerTransformer(), LogisticRegression(C=1.0, max_iter=1500)),
        "LDA_shrinkage": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "SVC_rbf_C3_balanced": lambda: make_pipeline(StandardScaler(), SVC(C=3.0, kernel="rbf", class_weight="balanced", probability=True, random_state=42)),
        "SVC_rbf_C3_unweighted": lambda: make_pipeline(StandardScaler(), SVC(C=3.0, kernel="rbf", probability=True, random_state=42)),
        "RandomForest_200_balanced": lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", min_samples_leaf=2, random_state=42, n_jobs=2),
        "RandomForest_200_unweighted": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=2),
        "ExtraTrees_200_balanced": lambda: ExtraTreesClassifier(n_estimators=200, class_weight="balanced_subsample", min_samples_leaf=2, random_state=42, n_jobs=2),
        "ExtraTrees_200_unweighted": lambda: ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=2),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=200, random_state=42),
        "MLP_64_32": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=400, early_stopping=True, random_state=42)),
        "KNN_7_distance": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance")),
    }

    cv_summary = {}
    for name, fn in models.items():
        preds, trues = [], []
        for tr_i, te_i in gkf.split(X_dev, y_dev, groups=rec_dev):
            clf = fn()
            clf.fit(X_dev[tr_i], y_dev[tr_i])
            preds.extend(clf.predict(X_dev[te_i]))
            trues.extend(y_dev[te_i])
        cv_summary[name] = {
            "group_cv_macro_f1": round(float(f1_score(trues, preds, average="macro")), 4),
            "group_cv_accuracy": round(float(accuracy_score(trues, preds)), 4),
        }

    # Evaluate top candidates on strictly held-out original test & unknown split
    held_out_eval = {}
    top_names = sorted(cv_summary.items(), key=lambda kv: kv[1]["group_cv_macro_f1"], reverse=True)[:5]
    best_cand_name = top_names[0][0]
    best_cand_obj = None
    best_cand_probs_test = None
    best_cand_pred_test = None
    best_cand_msp_ev = None

    for name, _ in top_names:
        clf = models[name]()
        clf.fit(X[tr], y[tr])
        p_val = clf.predict_proba(X[val])
        p_ev = clf.predict_proba(X[ev])
        pred_ev = clf.classes_[p_ev.argmax(axis=1)]
        f1 = float(f1_score(y[test], pred_ev[test_mask], average="macro"))
        acc = float(accuracy_score(y[test], pred_ev[test_mask]))
        prec = float(precision_score(y[test], pred_ev[test_mask], average="macro", zero_division=0))
        rec_s = float(recall_score(y[test], pred_ev[test_mask], average="macro", zero_division=0))
        q10 = float(np.quantile(p_val.max(axis=1), 0.10))
        ood_msp = eval_ood(1.0 - p_ev.max(axis=1), is_unk, 1.0 - q10)
        ece = ece_score((pred_ev[test_mask] == y[test]).astype(float), p_ev[test_mask].max(axis=1))
        held_out_eval[name] = {
            "group_cv_macro_f1": cv_summary[name]["group_cv_macro_f1"],
            "held_out_accuracy": round(acc, 4),
            "held_out_macro_precision": round(prec, 4),
            "held_out_macro_recall": round(rec_s, 4),
            "held_out_macro_f1": round(f1, 4),
            "ece": round(ece, 4),
            "ood_msp_q10_val": ood_msp,
            "confusion_matrix": confusion_matrix(y[test], pred_ev[test_mask], labels=known_classes).tolist(),
        }
        if name == best_cand_name:
            best_cand_obj = clf
            best_cand_probs_test = p_ev[test_mask].max(axis=1)
            best_cand_pred_test = pred_ev[test_mask]
            best_cand_msp_ev = 1.0 - p_ev.max(axis=1)

    # Feature importance (permutation importance of original model on validation set)
    orig_pipe = make_pipeline(
        StandardScaler(),
        Normalizer(),
        LogisticRegression(C=10, class_weight="balanced", max_iter=1000),
    ).fit(X[tr], y[tr])
    perm = permutation_importance(orig_pipe, X[val], y[val], n_repeats=8, random_state=42, scoring="f1_macro")
    top_feats = sorted(
        [{"mfcc_index": int(i), "importance_mean": round(float(perm.importances_mean[i]), 4)} for i in range(X.shape[1])],
        key=lambda d: d["importance_mean"],
        reverse=True,
    )[:8]

    # Mahalanobis distance OOD on frog features (fit on standardized X[tr])
    scaler = StandardScaler().fit(X[tr])
    xs_tr, xs_val, xs_ev = scaler.transform(X[tr]), scaler.transform(X[val]), scaler.transform(X[ev])
    mah_val = mahalanobis_min_dist(xs_tr, y[tr], xs_val)
    mah_ev = mahalanobis_min_dist(xs_tr, y[tr], xs_ev)
    frog_mah_ood = eval_ood(mah_ev, is_unk, float(np.quantile(mah_val, 0.90)))

    # Save best candidate separately using pickle-free summary + joblib
    import joblib
    cand_path = CAND_DIR / "frog_candidate_v2.joblib"
    joblib.dump({"model_name": best_cand_name, "classes": list(best_cand_obj.classes_), "estimator": best_cand_obj}, cand_path)

    return {
        "original_held_out": {
            "closed_macro_f1": round(base_f1, 4),
            "closed_accuracy": round(base_acc, 4),
            "ece": round(base_ece, 4),
            "val_optimal_T": round(temp_o, 4),
            "confusion_matrix": confusion_matrix(y[test], pred_ev_o[test_mask], labels=known_classes).tolist(),
        },
        "group_5fold_cv_train_val": cv_summary,
        "top5_held_out_comparison": held_out_eval,
        "mahalanobis_ood_q90_val": frog_mah_ood,
        "top_mfcc_features_val_permutation": top_feats,
        "saved_candidate": {
            "path": str(cand_path.relative_to(ROOT)),
            "selected_by_group_cv": best_cand_name,
        },
        "_plot": {
            "orig_probs": probs_ev_o[test_mask].max(axis=1),
            "orig_correct": (pred_ev_o[test_mask] == y[test]).astype(float),
            "cand_name": best_cand_name,
            "cand_probs": best_cand_probs_test,
            "cand_correct": (best_cand_pred_test == y[test]).astype(float),
            "ood_curves": {"Orig MSP": 1.0 - probs_ev_o.max(axis=1), "Cand MSP": best_cand_msp_ev, "Mahalanobis": mah_ev},
            "is_unk": is_unk,
        },
    }


def experiment_audio() -> dict:
    q = np.load(ROOT / "audio_features.npz")
    orig_m = np.load(ROOT / "audio_model.npz")
    X = q["X"].astype(np.float64)
    meta = q["meta"]
    files, y, s, src = meta[:, 0], meta[:, 1], meta[:, 2], meta[:, 3]
    tr, val, test, unk = s == "train", s == "val", s == "test", s == "unknown"
    ev = test | unk
    is_unk = unk[ev]
    test_mask = ~is_unk
    known_classes = orig_m["classes"].tolist()
    c2i = {c: i for i, c in enumerate(known_classes)}

    x_tr = normalize((X[tr] - orig_m["center"]) / orig_m["scale"])
    x_val = normalize((X[val] - orig_m["center"]) / orig_m["scale"])
    x_ev = normalize((X[ev] - orig_m["center"]) / orig_m["scale"])
    logits_val = x_val @ orig_m["W"].T + orig_m["b"]
    logits_ev = x_ev @ orig_m["W"].T + orig_m["b"]
    probs_val = softmax(logits_val)
    probs_ev = softmax(logits_ev)
    pred_ev = np.array(known_classes)[probs_ev.argmax(axis=1)]

    temp = fit_temperature(logits_val, np.array([c2i[v] for v in y[val]]))
    probs_ev_t = softmax(logits_ev / temp)
    base_ece = ece_score((pred_ev[test_mask] == y[test]).astype(float), probs_ev[test_mask].max(axis=1))
    t_ece = ece_score((pred_ev[test_mask] == y[test]).astype(float), probs_ev_t[test_mask].max(axis=1))

    # Diagnose missed unknowns (original rule!)
    ev_files = files[ev]
    ev_y = y[ev]
    ev_dist = 1.0 - (x_ev @ orig_m["centroids"].T).max(axis=1)
    sorted_p = np.sort(probs_ev, axis=1)
    ev_gap = probs_ev.max(axis=1) - sorted_p[:, -2]
    missed_unknowns = []
    for i in np.where(is_unk)[0]:
        if probs_ev[i].max() >= float(orig_m["floor"]) and ev_dist[i] <= float(orig_m["threshold"]) and ev_gap[i] >= float(orig_m["margin"]):
            missed_unknowns.append(
                {
                    "file": str(ev_files[i]),
                    "truth": str(ev_y[i]),
                    "pred": str(pred_ev[i]),
                    "score": round(float(probs_ev[i].max()), 4),
                    "distance": round(float(ev_dist[i]), 4),
                    "margin": round(float(ev_gap[i]), 4),
                }
            )

    # Compare OOD scorers calibrated ONLY on val
    val_msp = 1.0 - probs_val.max(axis=1)
    ev_msp = 1.0 - probs_ev.max(axis=1)
    val_energy = energy_score(logits_val, t=1.0)
    ev_energy = energy_score(logits_ev, t=1.0)
    val_dist = 1.0 - (x_val @ orig_m["centroids"].T).max(axis=1)
    val_mah = mahalanobis_min_dist(x_tr, y[tr], x_val)
    ev_mah = mahalanobis_min_dist(x_tr, y[tr], x_ev)

    # Hybrid rule: flag if MSP > q_msp OR energy > q_en
    def ood_sweep(name, s_val, s_ev):
        return {
            "q90_val": eval_ood(s_ev, is_unk, float(np.quantile(s_val, 0.90))),
            "q85_val": eval_ood(s_ev, is_unk, float(np.quantile(s_val, 0.85))),
            "q80_val": eval_ood(s_ev, is_unk, float(np.quantile(s_val, 0.80))),
        }

    # Fold-grouped CV across ESC folds 1-4 (128 clips)
    dev_mask = tr | val
    folds = np.array([f.split("-")[0] for f in files[dev_mask]])
    gkf = GroupKFold(n_splits=4)
    cv_c = {}
    for c_val in [1.0, 3.0, 10.0, 25.0]:
        preds, trues = [], []
        for tr_i, te_i in gkf.split(X[dev_mask], y[dev_mask], groups=folds):
            ctr = X[dev_mask][tr_i].mean(0)
            xt = normalize(X[dev_mask][tr_i] - ctr)
            xe = normalize(X[dev_mask][te_i] - ctr)
            clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000).fit(xt, y[dev_mask][tr_i])
            preds.extend(clf.predict(xe))
            trues.extend(y[dev_mask][te_i])
        cv_c[f"C={c_val}"] = {
            "fold_cv_macro_f1": round(float(f1_score(trues, preds, average="macro")), 4),
            "fold_cv_accuracy": round(float(accuracy_score(trues, preds)), 4),
        }

    return {
        "original_held_out": {
            "closed_macro_f1": round(float(f1_score(y[test], pred_ev[test_mask], average="macro")), 4),
            "closed_accuracy": round(float(accuracy_score(y[test], pred_ev[test_mask])), 4),
            "ece": round(base_ece, 4),
            "val_optimal_T": round(temp, 4),
            "temp_scaled_ece": round(t_ece, 4),
            "missed_unknown_count": len(missed_unknowns),
            "missed_unknowns": missed_unknowns,
        },
        "ood_scorer_comparison": {
            "msp": ood_sweep("msp", val_msp, ev_msp),
            "energy": ood_sweep("energy", val_energy, ev_energy),
            "cosine_dist": ood_sweep("cosine_dist", val_dist, ev_dist),
            "mahalanobis": ood_sweep("mahalanobis", val_mah, ev_mah),
        },
        "esc_fold_4cv_c_sweep": cv_c,
        "_plot": {
            "orig_probs": probs_ev[test_mask].max(axis=1),
            "orig_correct": (pred_ev[test_mask] == y[test]).astype(float),
            "temp_probs": probs_ev_t[test_mask].max(axis=1),
            "temp_correct": (pred_ev[test_mask] == y[test]).astype(float),
            "ood_curves": {"MSP": ev_msp, "Energy": ev_energy, "Cosine": ev_dist, "Mahalanobis": ev_mah},
            "is_unk": is_unk,
        },
    }


def make_plots(img: dict, frog: dict, audio: dict):
    plt.rcParams.update({"figure.facecolor": "#06100d", "axes.facecolor": "#091612", "axes.edgecolor": "#2e5e4b", "text.color": "#e8f3ec", "axes.labelcolor": "#b7d3c6", "xtick.color": "#9bb5a9", "ytick.color": "#9bb5a9"})

    # 1. Calibration reliability curves
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, title, data, label2, probs2 in [
        (axes[0], "Audio Calibration", audio["_plot"], "Temp-scaled", audio["_plot"]["temp_probs"]),
        (axes[1], "Image Calibration", img["_plot"], "Temp-scaled", img["_plot"]["temp_probs"]),
        (axes[2], "Frog Calibration", frog["_plot"], frog["_plot"]["cand_name"][:18], frog["_plot"]["cand_probs"]),
    ]:
        ax.plot([0, 1], [0, 1], "--", color="#607a6e", linewidth=1, label="Perfect")
        plot_reliability(ax, data["orig_probs"], data["orig_correct"], "Original", "#f3b562")
        corr2 = data["temp_correct"] if "temp_correct" in data else data["cand_correct"]
        plot_reliability(ax, probs2, corr2, label2, "#4de09d")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Mean Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.14)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "calibration_curves.png", dpi=150)
    plt.close(fig)

    # 2. Unknown detection ROC curves across all 3 modalities
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    palette = ["#4de09d", "#f3b562", "#63d3f2", "#e993b7"]
    for ax, title, data in [
        (axes[0], "Audio OOD ROC", audio["_plot"]),
        (axes[1], "Image OOD ROC", img["_plot"]),
        (axes[2], "Frog OOD ROC", frog["_plot"]),
    ]:
        ax.plot([0, 1], [0, 1], "--", color="#607a6e", linewidth=1)
        for (name, scores), col in zip(data["ood_curves"].items(), palette):
            fpr, tpr, _ = roc_curve(data["is_unk"], scores)
            auc = roc_auc_score(data["is_unk"], scores)
            ax.plot(fpr, tpr, linewidth=2, color=col, label=f"{name} ({auc:.3f})")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Known-Class FPR")
        ax.set_ylabel("Unknown TPR")
        ax.grid(alpha=0.14)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "ood_roc_comparison.png", dpi=150)
    plt.close(fig)


def main():
    img = experiment_image()
    frog = experiment_frog()
    audio = experiment_audio()
    make_plots(img, frog, audio)

    # Strip plot numpy arrays before saving JSON
    for d in (img, frog, audio):
        d.pop("_plot", None)

    summary = {"image": img, "frog": frog, "audio": audio}
    (EXP_DIR / "phase2_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
