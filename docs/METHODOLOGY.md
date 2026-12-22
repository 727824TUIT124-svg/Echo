# EchoTrace — Scientific Methodology & System Architecture

## 1. Architecture Overview
```
[ Audio / Image / CSV ] ──▶ [ FastAPI Ingestion & Quality Gate ]
                                    │
          ┌─────────────────────────┴─────────────────────────┐
          ▼                                                   ▼
  [ YAMNet ONNX (1024-D) ]                           [ DINOv2 ONNX (384-D) ]
          │                                                   │
          └──────────────► [ Open-Set Classifier ] ◄──────────┘
                            (LogReg + Centroid Dist)
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
 [ Competing Hypotheses ]   [ Challenge Prediction ]   [ Discovery Memory ]
       (H1 – H7)            (Counterfactual Tests)      (Cases ECH-U-XXXX)
```

## 2. Open-Set Recognition & Scientific Honesty
- **Uncalibrated Model Scores vs Probabilities**: Logistic regression softmax outputs (`model_score`) are explicitly separated from calibrated probabilities and are never presented as discovery probabilities.
- **Five Structured Outcomes**:
  1. `KNOWN_SPECIES`: Top score >= validation floor, centroid distance <= threshold, top-two margin >= margin threshold, and label is biological.
  2. `UNFAMILIAR_BIOLOGICAL_CANDIDATE`: Top score < validation floor (`unfamiliar_review`).
  3. `ENVIRONMENTAL_NOISE`: Top class in `{wind, rain, thunderstorm, engine}` passing thresholds.
  4. `AMBIGUOUS_OBSERVATION`: Centroid distance > threshold or narrow top-two margin.
  5. `EMPTY_FRAME`: Image-specific outcome when `empty` passes thresholds.

## 3. Signature Innovation — Challenge Prediction
EchoTrace actively tests its own predictions via deterministic counterfactuals:
- **Audio**: Original vs spectral-gated noise-reduced vs peak-energy 5s window vs amplitude-normalized.
- **Image**: Original vs salient/center subject crop vs background-only mask (detects habitat shortcut bias) vs autocontrast exposure normalization.

## 4. Competing Hypothesis Engine (H1–H7)
Every observation is evaluated against 7 hypotheses (`H1` Known species, `H2` Environmental interference, `H3` Distorted known species, `H4` Recording/camera artefact, `H5` Potentially unfamiliar biological pattern, `H6` Insufficient evidence, `H7` Multiple simultaneous biological sources) using only measurable numerical evidence.
