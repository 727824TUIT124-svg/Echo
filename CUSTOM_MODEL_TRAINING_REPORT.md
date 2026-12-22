# EchoTrace — Custom Model Training Report

## 1. Adaption AutoScientist Cloud Run
- **Status:** **Not executed** (`ADAPTION_API_KEY` not set in environment).
- **Workflow implemented:** [backend/integrations/adaption/training.py](backend/integrations/adaption/training.py) uses `client.datasets.upload_file(...)`, `client.datasets.adapt(..., estimate=True)`, and `client.autoscientist.create(dataset_id=..., training_method="instruction")`.
- **Target task:** Biodiversity evidence-reasoning model taking structured audio/image/metadata JSON and outputting `evidence_summary`, `ecological_plausibility`, `uncertainty_explanation`, `potential_interference`, `priority`, and `recommendation` — **complementing** (not replacing) YAMNet, DINOv2, and UCI Anuran classifiers.

## 2. Local Baseline Reasoning Benchmark (Explicitly NOT Adaption-Trained)
- Model: `TfidfVectorizer(ngram_range=(1, 2), max_features=1200)` + `LogisticRegression(C=2.0, class_weight="balanced")`
- Origin tag: **`local_baseline_not_adaption_trained`** (`adaption_autoscientist_trained: false`)
- Task: Predict investigation priority (`low` / `medium` / `high`) on the 108 grounded synthetic reasoning prompts.
- Evaluation (`StratifiedKFold(n_splits=5, seed=42)`):
  - **Accuracy:** `0.8889`
  - **Macro-F1:** `0.8586`
- *Caveat:* Evaluated on synthetic template prompts only; serves solely as the local baseline to compare against a future live Adaption AutoScientist run once `ADAPTION_API_KEY` is provided.
