import type {
  ClusterNode,
  HealthResponse,
  OverviewResponse,
  PredictResponse,
  PredictionRow,
  TaskKey,
} from './types';

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.error) msg = data.error;
    } catch {
      // ignore parse error
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => jsonFetch<HealthResponse>('/api/health'),
  overview: () => jsonFetch<OverviewResponse>('/api/overview'),
  predictions: (task: TaskKey, limit = 250) =>
    jsonFetch<{ task: TaskKey; provenance?: string; total: number; rows: PredictionRow[] }>(
      `/api/predictions/${task}?limit=${limit}`,
    ),
  unknowns: (task: TaskKey, limit = 200) =>
    jsonFetch<{ task: TaskKey; provenance?: string; total: number; rows: PredictionRow[] }>(
      `/api/unknowns/${task}?limit=${limit}`,
    ),
  metrics: (task: TaskKey) => jsonFetch<Record<string, unknown>>(`/api/metrics/${task}`),
  clusters: (task: 'audio' | 'image') =>
    jsonFetch<{ task: 'audio' | 'image'; provenance?: string; rows: ClusterNode[] }>(
      `/api/clusters/${task}`,
    ),
  predictAudio: async (file: File): Promise<PredictResponse> => {
    const form = new FormData();
    form.append('file', file);
    return jsonFetch<PredictResponse>('/api/predict/audio', { method: 'POST', body: form });
  },
  predictImage: async (file: File): Promise<PredictResponse> => {
    const form = new FormData();
    form.append('file', file);
    return jsonFetch<PredictResponse>('/api/predict/image', { method: 'POST', body: form });
  },
  predictFrog: async (features: number[]) =>
    jsonFetch<Record<string, unknown>>('/api/predict/frog', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features }),
    }),
  predictFile: async (file: File): Promise<PredictResponse> => {
    const form = new FormData();
    form.append('file', file);
    return jsonFetch<PredictResponse>('/api/predict', {
      method: 'POST',
      body: form,
    });
  },
};
