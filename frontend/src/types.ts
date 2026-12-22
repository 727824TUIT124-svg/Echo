export type TaskKey = 'audio' | 'image' | 'frog';

export interface TaskMetrics {
  task: TaskKey;
  proxy: number;
  train: number;
  validation: number;
  test_known: number;
  test_unfamiliar: number;
  held_out: string[];
  closed_macro_f1: number;
  closed_accuracy?: number;
  closed_macro_precision?: number;
  closed_macro_recall?: number;
  distance_auroc: number;
  distance_pr_auc?: number;
  confidence_auroc: number;
  confidence_pr_auc?: number;
  distance_unfamiliar_flagged: number;
  distance_known_flagged: number;
  confidence_unfamiliar_flagged: number;
  confidence_known_flagged: number;
  any_review_unfamiliar_flagged?: number;
  any_review_known_flagged?: number;
  unknown_tpr_any_review?: number;
  known_fpr_any_review?: number;
  matches_saved_metrics?: boolean;
}

export interface TaskSummary {
  task: TaskKey;
  provenance?: string;
  capability?: string;
  classes: string[];
  floor: number;
  threshold: number;
  margin: number;
  metrics: TaskMetrics;
  prediction_count: number;
  status_counts: Record<string, number>;
  cluster_summary: {
    queued: number;
    groups: number;
    unassigned: number;
  };
}

export interface OverviewResponse {
  provenance?: string;
  tasks: TaskSummary[];
  limitations: string;
}

export interface PredictionRow {
  source: string;
  truth: string;
  group: string;
  split: string;
  status: string;
  closest_prediction: string;
  score: string;
  distance: string;
  score_floor: string;
  threshold: string;
}

export interface ClusterNode {
  file: string;
  cluster: number;
  independent_sources: number;
  truth: string;
  split: string;
  status: string;
  closest_prediction: string;
  score: number | null;
  distance: number | null;
}

export interface TopMatch {
  class: string;
  score: number;
}

export interface InferenceResultItem {
  status: string;
  closest_prediction: string;
  predicted_class?: string;
  score: number;
  confidence?: number;
  novelty_score?: number;
  distance: number;
  margin?: number;
  margin_threshold?: number;
  score_floor: number;
  threshold: number;
  requires_review?: boolean;
  explanation?: string;
  top_matches?: TopMatch[];
  start?: number;
  end?: number;
}

export interface ClipSummary {
  status: string;
  predicted_class: string;
  mean_confidence: number;
  mean_distance: number;
  mean_novelty_score: number;
  segments_total: number;
  segments_requiring_review: number;
  requires_review: boolean;
}

export interface PredictResponse {
  file: string;
  modality: 'audio' | 'image';
  provenance?: string;
  duration_s: number | null;
  waveform: number[] | null;
  clip_summary?: ClipSummary;
  results: InferenceResultItem[];
}

export interface HealthResponse {
  ok: boolean;
  all_live_encoders_ready?: boolean;
  encoders: { audio: boolean; image: boolean };
  models: Record<TaskKey, boolean>;
  videos?: string[];
}
