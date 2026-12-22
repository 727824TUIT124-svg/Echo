# EchoTrace — Synthetic Data Validation Report

Source generator & validator: [backend/integrations/adaption/synthetic_generator.py](backend/integrations/adaption/synthetic_generator.py)  
Artifact: `experiments/adaption/echotrace_synthetic_reasoning.jsonl`

## Scientific Integrity Guarantees
- **Every row** carries `"is_synthetic": true` and `"provenance": "synthetic_template_grounded"`.
- **Zero held-out test leakage:** `"derived_from_held_out_test": false` across all 108 rows.
- Synthetic rows are structured biodiversity **evidence-reasoning instruction pairs** (`prompt`/`completion` JSON), **never** presented as real wildlife recordings or camera-trap photographs.

## Validation Summary (`experiments/adaption/adaption_pipeline_report.json`)
- **Total rows:** 108 (9 official scenarios × 12 rows each)
- **Validator result:** **`valid: true`**, **`error_count: 0`**
- **All labeled synthetic:** `true`
- **Zero held-out leakage:** `true`
- **Forbidden species-discovery claim check:** passed (earlier phrasing negation caught and replaced with `"unverified candidate requiring taxonomic review"`).

## Scenario & Priority Coverage
| Scenario | Rows |
| --- | :---: |
| `known_species` | 12 |
| `unfamiliar_biological` | 12 |
| `environmental_noise` | 12 |
| `ambiguous_acoustic` | 12 |
| `conflicting_multimodal` | 12 |
| `missing_visual` | 12 |
| `missing_acoustic` | 12 |
| `uncertain_classification` | 12 |
| `ecological_plausibility` | 12 |

Priority balance: `medium`: 60, `high`: 24, `low`: 24.
