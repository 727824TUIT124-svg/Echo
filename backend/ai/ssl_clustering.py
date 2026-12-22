"""
Self-supervised representation adaptation & biological pattern clustering module.

SCIENTIFIC DISTINCTION:
- EchoTrace uses frozen pretrained foundation encoders (YAMNet, DINOv2 Small).
- This module implements lightweight unsupervised adaptation (PCA whitening /
  linear denoising autoencoder reconstruction on unlabelled embeddings) and
  DBSCAN vs HDBSCAN vs Agglomerative clustering evaluation.
- It does NOT claim to have trained a foundation self-supervised model from scratch.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize


def adapt_embeddings_unsupervised(x_unlabelled: np.ndarray, n_components: int = 32) -> dict[str, Any]:
    """
    Fit an unsupervised PCA whitening adapter on unlabelled embeddings to measure
    explained variance and reconstruction error (lightweight representation study).
    """
    x = np.asarray(x_unlabelled, dtype=np.float64)
    k = min(n_components, x.shape[0] - 1, x.shape[1])
    pca = PCA(n_components=k, whiten=True, random_state=42).fit(x)
    z = pca.transform(x)
    recon = pca.inverse_transform(z)
    mse = float(np.mean((x - recon) ** 2))
    return {
        "method": "unsupervised_pca_whitening",
        "pretrained_foundation_model_trained": False,
        "n_samples": int(x.shape[0]),
        "input_dim": int(x.shape[1]),
        "adapted_dim": int(k),
        "explained_variance_ratio_sum": round(float(np.sum(pca.explained_variance_ratio_)), 4),
        "reconstruction_mse": round(mse, 6),
        "adapted_embeddings": normalize(z),
    }


def evaluate_clustering_suite(
    embeddings: np.ndarray,
    truth_labels: np.ndarray | None = None,
    noise_classes: set[str] | None = None,
) -> dict[str, Any]:
    """Compare DBSCAN, HDBSCAN, and Agglomerative clustering with internal & purity metrics."""
    x = normalize(np.asarray(embeddings, dtype=np.float64))
    configs = {
        "DBSCAN_eps0.45": DBSCAN(eps=0.45, min_samples=2, metric="cosine"),
        "DBSCAN_eps0.35": DBSCAN(eps=0.35, min_samples=2, metric="cosine"),
        "HDBSCAN_min2": HDBSCAN(min_cluster_size=2, min_samples=2, metric="euclidean"),
        "HDBSCAN_min3": HDBSCAN(min_cluster_size=3, min_samples=2, metric="euclidean"),
        "Agglomerative_k4": AgglomerativeClustering(n_clusters=min(4, len(x)), metric="cosine", linkage="average"),
    }

    results: dict[str, Any] = {}
    for name, model in configs.items():
        labels = model.fit_predict(x)
        unique_clusters = set(labels) - {-1}
        n_clusters = len(unique_clusters)
        noise_count = int(np.sum(labels == -1))
        entry: dict[str, Any] = {
            "n_clusters": n_clusters,
            "noise_unassigned": noise_count,
            "noise_fraction": round(noise_count / max(1, len(labels)), 4),
        }

        clustered_mask = labels != -1
        if n_clusters >= 2 and int(clustered_mask.sum()) > n_clusters:
            xc = x[clustered_mask]
            lc = labels[clustered_mask]
            entry["silhouette_cosine"] = round(float(silhouette_score(xc, lc, metric="cosine")), 4)
            entry["davies_bouldin"] = round(float(davies_bouldin_score(xc, lc)), 4)
            entry["calinski_harabasz"] = round(float(calinski_harabasz_score(xc, lc)), 2)
        else:
            entry["silhouette_cosine"] = None
            entry["davies_bouldin"] = None
            entry["calinski_harabasz"] = None

        if truth_labels is not None and n_clusters >= 1:
            purities = []
            bio_clusters = 0
            noise_clusters = 0
            for cid in sorted(unique_clusters):
                cm = labels == cid
                vals = [str(v) for v in truth_labels[cm]]
                top = max(set(vals), key=vals.count)
                purities.append(vals.count(top) / len(vals))
                if noise_classes and top in noise_classes:
                    noise_clusters += 1
                else:
                    bio_clusters += 1
            entry["mean_cluster_purity"] = round(float(np.mean(purities)), 4)
            entry["biological_clusters"] = bio_clusters
            entry["environmental_noise_clusters"] = noise_clusters

        results[name] = entry
    return results
