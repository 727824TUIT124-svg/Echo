import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Eye, ZoomIn, ZoomOut, Box } from 'lucide-react';
import { api, API_BASE } from '../api/client';
import { DecisionBadge } from '../components/DecisionBadge';
import { ChallengePanel } from '../components/ChallengePanel';

export const VisionLabPage: React.FC = () => {
  const qc = useQueryClient();
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showBoxes, setShowBoxes] = useState(true);

  const { data: imageObs = [] } = useQuery({
    queryKey: ['observations', 'image'],
    queryFn: () => api.observations({ modality: 'image' }),
  });

  const activeId = selectedId ?? imageObs[0]?.id ?? null;

  const { data: obs } = useQuery({
    queryKey: ['observation', activeId],
    queryFn: () => api.observation(activeId!),
    enabled: activeId !== null,
  });

  const challengeMutation = useMutation({
    mutationFn: (id: number) => api.challenge(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['observation', activeId] }),
  });

  const quality = obs?.quality_details;
  const detections = obs?.detections || [];

  return (
    <div className="space-y-5">
      {/* Image Selector */}
      <div className="rounded-lg border border-[#24312C] bg-[#101715] p-3 flex items-center gap-2 overflow-x-auto">
        <span className="text-xs text-[#93A49C] shrink-0">Camera-Trap Frames:</span>
        {imageObs.length === 0 ? (
          <span className="text-xs text-[#93A49C]">No camera-trap images uploaded yet.</span>
        ) : (
          imageObs.map((o) => (
            <button
              key={o.id}
              onClick={() => {
                setSelectedId(o.id);
                setZoom(1);
              }}
              className={`px-2.5 py-1 rounded text-xs font-mono border shrink-0 cursor-pointer ${
                activeId === o.id
                  ? 'bg-[#151E1B] border-[#34D399] text-[#34D399]'
                  : 'bg-[#0B100F] border-[#24312C] text-[#93A49C] hover:text-[#F3F7F5]'
              }`}
            >
              {o.observation_code} · {o.source_file}
            </button>
          ))
        )}
      </div>

      {obs && (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* Image Viewer */}
            <div className="lg:col-span-2 rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <DecisionBadge decision={obs.decision} />
                  <span className="text-sm font-semibold text-[#F3F7F5]">
                    {obs.predicted_category}
                  </span>
                  <span className="text-xs font-mono text-[#93A49C]">
                    score {obs.model_score?.toFixed(4)}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    onClick={() => setShowBoxes((b) => !b)}
                    className={`px-2.5 py-1 rounded text-xs border flex items-center gap-1 cursor-pointer ${
                      showBoxes
                        ? 'bg-[#151E1B] border-[#22D3EE]/50 text-[#22D3EE]'
                        : 'bg-[#0B100F] border-[#24312C] text-[#93A49C]'
                    }`}
                  >
                    <Box className="w-3.5 h-3.5" />
                    Proposals ({detections.length})
                  </button>
                  <button
                    onClick={() => setZoom((z) => Math.max(0.5, z - 0.25))}
                    className="p-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#93A49C] hover:text-[#F3F7F5] cursor-pointer"
                  >
                    <ZoomOut className="w-3.5 h-3.5" />
                  </button>
                  <span className="text-xs font-mono px-1.5 text-[#93A49C]">{(zoom * 100).toFixed(0)}%</span>
                  <button
                    onClick={() => setZoom((z) => Math.min(2.5, z + 0.25))}
                    className="p-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#93A49C] hover:text-[#F3F7F5] cursor-pointer"
                  >
                    <ZoomIn className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              <div className="relative overflow-auto max-h-[460px] rounded border border-[#24312C] bg-[#080C0B] flex items-center justify-center p-2">
                {obs.has_media ? (
                  <div
                    className="relative inline-block transition-transform duration-150"
                    style={{ transform: `scale(${zoom})`, transformOrigin: 'center' }}
                  >
                    <img
                      src={`${API_BASE}/observations/${obs.id}/media`}
                      alt={obs.source_file || 'Camera trap frame'}
                      className="max-h-[420px] w-auto rounded"
                    />
                    {showBoxes &&
                      detections.map((d: any, i: number) => (
                        <div
                          key={i}
                          style={{
                            left: `${d.x * 100}%`,
                            top: `${d.y * 100}%`,
                            width: `${d.w * 100}%`,
                            height: `${d.h * 100}%`,
                          }}
                          className="absolute border-2 border-[#22D3EE] bg-[#22D3EE]/5 pointer-events-none"
                        >
                          <span className="absolute -top-5 left-0 px-1 py-0.5 bg-[#080C0B]/90 text-[#22D3EE] text-[10px] font-mono whitespace-nowrap">
                            Region {i + 1} (saliency)
                          </span>
                        </div>
                      ))}
                  </div>
                ) : (
                  <div className="py-16 text-xs text-[#93A49C]">Image file unavailable</div>
                )}
              </div>
              <p className="text-[11px] text-[#93A49C] italic">
                Bounding boxes represent OpenCV saliency foreground proposals unless MegaDetector is installed; they are never fabricated species detections.
              </p>
            </div>

            {/* Image Quality & Background Dependency */}
            <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#93A49C]">
                <Eye className="w-4 h-4 text-[#22D3EE]" />
                Visual Quality Assessment
              </div>
              <div className="grid grid-cols-2 gap-2.5 text-xs">
                <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
                  <div className="text-[#93A49C] text-[11px]">Quality Score</div>
                  <div className="font-mono-num text-base font-semibold text-[#34D399]">
                    {quality?.quality_score != null ? `${(quality.quality_score * 100).toFixed(0)}%` : '—'}
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
                  <div className="text-[#93A49C] text-[11px]">Sharpness (Laplacian)</div>
                  <div className="font-mono-num text-base font-semibold text-[#F3F7F5]">
                    {quality?.laplacian_variance ?? '—'}
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
                  <div className="text-[#93A49C] text-[11px]">Brightness</div>
                  <div className="font-mono-num text-sm text-[#F3F7F5]">
                    {quality?.brightness != null ? `${(quality.brightness * 100).toFixed(0)}%` : '—'}
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
                  <div className="text-[#93A49C] text-[11px]">Center Focus Ratio</div>
                  <div className="font-mono-num text-sm text-[#F3F7F5]">
                    {quality?.center_focus_ratio ?? '—'}
                  </div>
                </div>
              </div>

              {quality?.warnings?.length > 0 && (
                <div className="space-y-1">
                  {quality.warnings.map((w: string, i: number) => (
                    <div key={i} className="text-[11px] text-[#FBBF24] bg-[#FBBF24]/10 border border-[#FBBF24]/30 rounded px-2.5 py-1.5">
                      ⚠ {w}
                    </div>
                  ))}
                </div>
              )}

              {obs.evidence?.alternatives && (
                <div className="pt-2 border-t border-[#24312C]">
                  <div className="text-[11px] font-semibold text-[#93A49C] mb-1.5">
                    DINOv2 Classifier Candidates
                  </div>
                  <div className="space-y-1">
                    {obs.evidence.alternatives.map((alt: any, i: number) => (
                      <div
                        key={i}
                        className="flex items-center justify-between px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-xs font-mono"
                      >
                        <span className="text-[#F3F7F5]">{alt.label}</span>
                        <span className="text-[#93A49C]">{alt.model_score.toFixed(4)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

          <ChallengePanel
            challenge={obs.challenge}
            loading={challengeMutation.isPending}
            onRunChallenge={() => challengeMutation.mutate(obs.id)}
          />
        </>
      )}
    </div>
  );
};
