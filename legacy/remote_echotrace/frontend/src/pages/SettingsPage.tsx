import React, { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Save } from 'lucide-react';
import { api } from '../api/client';

export const SettingsPage: React.FC = () => {
  const qc = useQueryClient();
  const { data: settings } = useQuery({ queryKey: ['settings'], queryFn: api.settings });
  const { data: modelsStatus } = useQuery({ queryKey: ['modelsStatus'], queryFn: api.modelsStatus });
  const [form, setForm] = useState<any>(null);
  const [savedMsg, setSavedMsg] = useState(false);

  useEffect(() => {
    if (settings) setForm(settings);
  }, [settings]);

  const saveMutation = useMutation({
    mutationFn: () => api.updateSettings(form),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['settings'] });
      setSavedMsg(true);
      setTimeout(() => setSavedMsg(false), 3000);
    },
  });

  if (!form) return <div className="text-xs text-[#93A49C]">Loading configuration...</div>;

  return (
    <div className="max-w-3xl space-y-5">
      {savedMsg && (
        <div className="rounded border border-[#34D399]/40 bg-[#34D399]/10 px-4 py-2.5 text-xs text-[#34D399]">
          Settings saved to SQLite — active for all subsequent inference, clustering, and priority scoring.
        </div>
      )}

      <div className="rounded-lg border border-[#24312C] bg-[#101715] p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-[#F3F7F5]">Inference & Threshold Configuration</h2>
            <p className="text-xs text-[#93A49C]">All parameters directly control backend ML logic.</p>
          </div>
          <span className="font-mono text-xs text-[#22D3EE]">{form.model_version}</span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
          <div>
            <label className="block text-[#93A49C] mb-1">Audio Window Length (seconds)</label>
            <input
              type="number"
              step="0.5"
              value={form.audio_window_seconds}
              onChange={(e) => setForm({ ...form, audio_window_seconds: parseFloat(e.target.value) })}
              className="w-full px-3 py-1.5 rounded bg-[#0B100F] border border-[#24312C] font-mono text-[#F3F7F5]"
            />
          </div>
          <div>
            <label className="block text-[#93A49C] mb-1">Audio Overlap (seconds)</label>
            <input
              type="number"
              step="0.5"
              value={form.audio_overlap_seconds}
              onChange={(e) => setForm({ ...form, audio_overlap_seconds: parseFloat(e.target.value) })}
              className="w-full px-3 py-1.5 rounded bg-[#0B100F] border border-[#24312C] font-mono text-[#F3F7F5]"
            />
          </div>
          <div>
            <label className="block text-[#93A49C] mb-1">DBSCAN Clustering Epsilon (cosine)</label>
            <input
              type="number"
              step="0.05"
              value={form.clustering_eps}
              onChange={(e) => setForm({ ...form, clustering_eps: parseFloat(e.target.value) })}
              className="w-full px-3 py-1.5 rounded bg-[#0B100F] border border-[#24312C] font-mono text-[#F3F7F5]"
            />
          </div>
          <div>
            <label className="block text-[#93A49C] mb-1">Discovery Memory Similarity Threshold</label>
            <input
              type="number"
              step="0.02"
              value={form.similarity_threshold}
              onChange={(e) => setForm({ ...form, similarity_threshold: parseFloat(e.target.value) })}
              className="w-full px-3 py-1.5 rounded bg-[#0B100F] border border-[#24312C] font-mono text-[#F3F7F5]"
            />
          </div>
          <div>
            <label className="block text-[#93A49C] mb-1">Uncertainty Score Floor Override (blank = model default)</label>
            <input
              type="number"
              step="0.02"
              placeholder="Model validation quantile"
              value={form.uncertainty_floor_override ?? ''}
              onChange={(e) =>
                setForm({
                  ...form,
                  uncertainty_floor_override: e.target.value === '' ? null : parseFloat(e.target.value),
                })
              }
              className="w-full px-3 py-1.5 rounded bg-[#0B100F] border border-[#24312C] font-mono text-[#F3F7F5]"
            />
          </div>
          <div>
            <label className="block text-[#93A49C] mb-1">Centroid Distance Threshold Override</label>
            <input
              type="number"
              step="0.02"
              placeholder="Model validation quantile"
              value={form.distance_threshold_override ?? ''}
              onChange={(e) =>
                setForm({
                  ...form,
                  distance_threshold_override: e.target.value === '' ? null : parseFloat(e.target.value),
                })
              }
              className="w-full px-3 py-1.5 rounded bg-[#0B100F] border border-[#24312C] font-mono text-[#F3F7F5]"
            />
          </div>
        </div>

        <button
          onClick={() => saveMutation.mutate()}
          disabled={saveMutation.isPending}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-[#34D399] text-[#080C0B] text-xs font-semibold cursor-pointer"
        >
          <Save className="w-3.5 h-3.5" />
          Save Configuration
        </button>
      </div>

      <div className="rounded-lg border border-[#24312C] bg-[#101715] p-5 space-y-2 text-xs">
        <div className="font-semibold text-[#F3F7F5]">Runtime & Optional Encoders</div>
        <div className="text-[#93A49C]">Compute Device: <span className="font-mono text-[#F3F7F5]">{modelsStatus?.device || 'CPU'}</span></div>
        <div className="text-[#93A49C]">Google Perch: <span className="font-mono text-[#93A49C]">{modelsStatus?.encoders?.perch?.note}</span></div>
        <div className="text-[#93A49C]">BioCLIP: <span className="font-mono text-[#93A49C]">{modelsStatus?.encoders?.bioclip?.note}</span></div>
        <div className="text-[#93A49C]">MegaDetector: <span className="font-mono text-[#93A49C]">{modelsStatus?.encoders?.megadetector?.note}</span></div>
      </div>
    </div>
  );
};
