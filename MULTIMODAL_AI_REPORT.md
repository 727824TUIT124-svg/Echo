# EchoTrace — Multimodal AI Report

Implementation: [backend/ai/multimodal.py](backend/ai/multimodal.py)  
Results: [experiments/phase4_science_results.json](experiments/phase4_science_results.json)

## Supported Fusion Modes
- `audio_only`
- `image_only`
- `independent_aggregation` (average confidence, max novelty)
- `calibrated_late_fusion` (reliability-weighted: `0.60` audio / `0.40` image, reflecting audited CV F1 `0.8687` vs. site-disjoint `0.5820`)
- `confidence_aware_fusion` (default; weights scaled dynamically by `0.5 + confidence`)

## Architectural Scenario Verification
*Explicitly non-paired synthetic scenarios — **no paired real wildlife audio+image dataset is bundled with EchoTrace**, so supervised fusion improvement is NOT claimed (`paired_event_validated: false`).*

| Scenario | Strategy | Final Status | Review? | Fused Conf | Metadata-Adj Conf | Consistency |
| --- | --- | --- | :---: | :---: | :---: | --- |
| `unfamiliar_both` (`frog` 0.28 + `raccoon` 0.35, full metadata) | `confidence_aware_fusion` | `requires_expert_review` | Yes | 0.3095 | 0.3095 | `taxonomic_conflict` |
| `noise_and_empty` (`rain` 0.91 + `empty` 0.88) | `confidence_aware_fusion` | `environmental_noise` | No | 0.8982 | 0.8106 | `consistent_non_biological` |
| `cross_modal_conflict` (`dog` 0.82 + `bobcat` 0.78) | `confidence_aware_fusion` | `requires_expert_review` | Yes | 0.8043 | 0.7521 | `taxonomic_conflict` |
| `missing_image_audio_only` (`rooster` 0.76) | `audio_only` | `known_species` | No | 0.7600 | 0.6859 | `single_modality_or_missing` |
| `missing_audio_image_only` (`bobcat` 0.35) | `image_only` | `unfamiliar_biological` | Yes | 0.3500 | 0.3159 | `single_modality_or_missing` |

## Safety Rule
EchoTrace **never** assumes independently uploaded audio and image files came from the same animal. Conflicting detections route straight to `requires_expert_review`.
