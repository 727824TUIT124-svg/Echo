# EchoTrace — Ecological Reasoning & Pattern Discovery Report

Implementation: [backend/ai/ecological.py](backend/ai/ecological.py), [backend/ai/ssl_clustering.py](backend/ai/ssl_clustering.py)

## 1. Taxonomic & Temporal Context Engine
- Verified taxonomic mappings (`kingdom`, `class`, `order`, `family`, `genus`, `type`) across all 10 ESC-50 audio labels, 8 Caltech camera-trap labels, and 10 UCI Anuran species.
- Real timestamp parser maps ISO/Caltech timestamps to month, hour, and diel period (`dawn`, `day`, `dusk`, `night`) — returns `provided: false` when absent or malformed.
- **No fabricated context:** missing `site`, `timestamp`, or `habitat` explicitly lowers `certainty_factor` (`0.35` with zero metadata → `1.00` with all three present).
- Cross-modal consistency states: `exact_species_agreement`, `same_family_partial_agreement`, `taxonomic_conflict`, `off_frame_or_masked_fauna`, `silent_animal_with_noise`, `consistent_non_biological`, `single_modality_or_missing`.

## 2. Self-Supervised Learning Scope (Honest Distinction)
- EchoTrace uses **frozen pretrained foundation encoders** (`YAMNet` & `DINOv2 Small`) — it does **not** claim to have trained a foundation SSL model from scratch.
- Lightweight unsupervised PCA whitening adaptation (`adapt_embeddings_unsupervised`, 32 dims) on dev embeddings:
  - **Audio** (`128` dev clips, `1024 → 32`): **`98.86%`** explained variance, recon MSE `0.002999`.
  - **Image** (`64` dev images, `384 → 32`): **`85.94%`** explained variance, recon MSE `0.50121`.

## 3. Unsupervised Biological Pattern Clustering Comparison
| Modality & Subset | Algorithm | Clusters | Noise Frac | Silhouette (cos) | Mean Purity | Bio / Noise Clusters |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| Audio (eval known+unk) | `DBSCAN_eps0.45` | 2 | 1.4% | 0.7148 | 0.3393 | 2 / 0 |
| Audio (eval known+unk) | **`HDBSCAN_min2`** | **18** | **8.3%** | 0.4903 | **0.9750** | **13 / 5** |
| Audio (unknown-only) | `DBSCAN_eps0.45` | 2 | 0.0% | 0.8295 | 0.5433 | 2 / 0 |
| Audio (unknown-only) | **`HDBSCAN_min2`** | **3** | **2.5%** | 0.7736 | **0.7551** | **3 / 0** |
| Audio (unknown-only) | `Agglomerative_k4` | 4 | 0.0% | 0.5483 | 0.8929 | 4 / 0 |
| Image (unknown-only) | `DBSCAN_eps0.45` | 6 | 40.0% | 0.4280 | **1.0000** | 6 / 0 |
| Image (unknown-only) | **`HDBSCAN_min2`** | **9** | **25.0%** | 0.3498 | **1.0000** | **9 / 0** |
