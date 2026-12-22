export const API_BASE = '/api';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      // ignore parse error
    }
    throw new Error(msg);
  }
  return res.json();
}

export interface ObservationSummary {
  id: number;
  observation_code: string;
  modality: string;
  source_file?: string;
  station_id?: string;
  latitude?: number;
  longitude?: number;
  timestamp?: string;
  habitat?: string;
  temperature?: number;
  humidity?: number;
  device?: string;
  notes?: string;
  decision: string;
  predicted_category?: string;
  candidate_species?: string;
  model_score?: number;
  calibrated_confidence?: number | null;
  novelty_score?: number;
  distance_to_centroid?: number;
  score_floor?: number;
  distance_threshold?: number;
  signal_quality?: number;
  recommended_action?: string;
  priority_score?: number;
  review_status: string;
  verified_label?: string;
  investigation_id?: number;
  is_duplicate: boolean;
  created_at?: string;
  has_media?: boolean;
  segments?: any;
  evidence?: any;
  hypotheses?: any[];
  challenge?: any;
  quality_details?: any;
  detections?: any[];
  priority_breakdown?: any;
}

export const api = {
  health: () => request<{ status: string; observations_count: number; investigations_count: number }>('/health'),
  modelsStatus: () => request<any>('/models/status'),
  observations: (params?: { modality?: string; decision?: string }) => {
    const qs = new URLSearchParams();
    if (params?.modality) qs.set('modality', params.modality);
    if (params?.decision) qs.set('decision', params.decision);
    const q = qs.toString();
    return request<ObservationSummary[]>(`/observations${q ? `?${q}` : ''}`);
  },
  observation: (id: number) => request<ObservationSummary>(`/observations/${id}`),
  analyzeAudio: (file: File, metadata: Record<string, any>) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('metadata', JSON.stringify(metadata));
    return request<ObservationSummary>('/analyze/audio', { method: 'POST', body: fd });
  },
  analyzeImage: (file: File, metadata: Record<string, any>) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('metadata', JSON.stringify(metadata));
    return request<ObservationSummary>('/analyze/image', { method: 'POST', body: fd });
  },
  analyzeBatch: (files: File[], metadata: Record<string, any>) => {
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f));
    fd.append('metadata', JSON.stringify(metadata));
    return request<any>('/analyze/batch', { method: 'POST', body: fd });
  },
  analyzeMetadata: (payload: { rows: Record<string, any>[]; column_mapping?: Record<string, string>; station_id?: string; habitat?: string }) =>
    request<any>('/analyze/metadata', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  analyzeMultimodal: (observation_ids: number[], notes?: string) =>
    request<any>('/analyze/multimodal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ observation_ids, notes }),
    }),
  challenge: (observation_id: number) =>
    request<any>('/challenge', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ observation_id }),
    }),
  clusters: (modality: 'audio' | 'image', method: 'pca' | 'umap' = 'pca') =>
    request<any>(`/clusters?modality=${modality}&method=${method}`),
  investigations: (status?: string) =>
    request<any[]>(`/investigations${status ? `?status=${status}` : ''}`),
  investigation: (id: number) => request<any>(`/investigations/${id}`),
  verifyInvestigation: (id: number, body: Record<string, any>) =>
    request<any>(`/investigations/${id}/verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  species: () => request<any[]>('/species'),
  addSpeciesReference: (body: Record<string, any>) =>
    request<any>('/species/reference', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  negativeEvidence: () => request<any[]>('/negative-evidence'),
  metrics: () => request<any>('/metrics'),
  benchmark: (body: { task: string; stress_test?: string; intensity?: number }) =>
    request<any>('/benchmark', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  settings: () => request<any>('/settings'),
  updateSettings: (body: Record<string, any>) =>
    request<any>('/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
};
