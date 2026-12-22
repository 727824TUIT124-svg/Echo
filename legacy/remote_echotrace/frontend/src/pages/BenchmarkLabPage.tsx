import React, { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Gauge, Play } from 'lucide-react';
import { api } from '../api/client';

export const BenchmarkLabPage: React.FC = () => {
  const [task, setTask] = useState<'audio' | 'image' | 'frog'>('audio');
  const [stressTest, setStressTest] = useState('noise');
  const [intensity, setIntensity] = useState(0.35);

  const { data: savedMetrics } = useQuery({ queryKey: ['metrics'], queryFn: api.metrics });

  const benchMutation = useMutation({
    mutationFn: () => api.benchmark({ task, stress_test: stressTest, intensity }),
  });

  const res = benchMutation.data;
  const currentSaved = savedMetrics?.[task];

  return (
    <div className="space-y-5">
      {/* Controls */}
      <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <div>
            <label className="block text-[10px] text-[#93A49C] mb-1">Task Dataset</label>
            <select
              value={task}
              onChange={(e) => setTask(e.target.value as any)}
              className="px-3 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5]"
            >
              <option value="audio">Audio (ESC-50 / YAMNet)</option>
              <option value="image">Image (Caltech Traps / DINOv2)</option>
              <option value="frog">Frog Calls (UCI 22 MFCCs)</option>
            </select>
          </div>

          <div>
            <label className="block text-[10px] text-[#93A49C] mb-1">Controlled Stress Test</label>
            <select
              value={stressTest}
              onChange={(e) => setStressTest(e.target.value)}
              className="px-3 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5]"
            >
              <option value="none">Baseline Only (No Perturbation)</option>
              <option value="noise">Add Environmental Noise</option>
              <option value="volume">Reduce Signal Volume / Gain</option>
              <option value="blur">Apply Feature Blur / Smoothing</option>
              <option value="brightness">Reduce Exposure / Brightness</option>
              <option value="drop_modality">Drop / Mask Feature Channels</option>
              <option value="contradictory">Inject Contradictory Blend</option>
            </select>
          </div>

          <div>
            <label className="block text-[10px] text-[#93A49C] mb-1">
              Perturbation Intensity ({(intensity * 100).toFixed(0)}%)
            </label>
            <input
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={intensity}
              onChange={(e) => setIntensity(parseFloat(e.target.value))}
              className="accent-[#34D399]"
            />
          </div>
        </div>

        <button
          onClick={() => benchMutation.mutate()}
          disabled={benchMutation.isPending}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-[#34D399] text-[#080C0B] text-xs font-semibold hover:bg-[#34D399]/90 cursor-pointer"
        >
          <Play className="w-3.5 h-3.5" />
          {benchMutation.isPending ? 'Evaluating...' : 'Run Measured Evaluation'}
        </button>
      </div>

      {/* Saved Starter-Kit Baseline Summary */}
      {currentSaved && (
        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-semibold text-[#F3F7F5]">
              <Gauge className="w-4 h-4 text-[#22D3EE]" />
              Saved Kit Baseline ({task}_metrics.json)
            </div>
            <span className="text-[11px] font-mono text-[#93A49C]">
              Held-out unknown: {currentSaved.held_out?.join(', ')}
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
            <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
              <div className="text-[#93A49C] text-[11px]">Closed Macro F1</div>
              <div className="font-mono-num text-base font-semibold text-[#34D399]">
                {currentSaved.closed_macro_f1?.toFixed(4)}
              </div>
            </div>
            <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
              <div className="text-[#93A49C] text-[11px]">Confidence AUROC</div>
              <div className="font-mono-num text-base font-semibold text-[#22D3EE]">
                {currentSaved.confidence_auroc?.toFixed(4)}
              </div>
            </div>
            <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
              <div className="text-[#93A49C] text-[11px]">Distance AUROC</div>
              <div className="font-mono-num text-base font-semibold text-[#FBBF24]">
                {currentSaved.distance_auroc?.toFixed(4)}
              </div>
            </div>
            <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
              <div className="text-[#93A49C] text-[11px]">Test Known / Unk</div>
              <div className="font-mono-num text-sm text-[#F3F7F5]">
                {currentSaved.test_known} / {currentSaved.test_unfamiliar}
              </div>
            </div>
            <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
              <div className="text-[#93A49C] text-[11px]">Flagged Unk (Conf/Dist)</div>
              <div className="font-mono-num text-sm text-[#F3F7F5]">
                {currentSaved.confidence_unfamiliar_flagged} / {currentSaved.distance_unfamiliar_flagged}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Before vs After Stress Test Comparison */}
      {res && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#93A49C]">
              Before vs After Stress Test ({res.stress_test})
            </h3>
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-[#24312C] text-[#93A49C] font-mono">
                  <th className="py-2">Metric</th>
                  <th className="py-2">Baseline</th>
                  {res.stressed && <th className="py-2">Stressed</th>}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#24312C]/60 font-mono-num">
                {[
                  ['Closed Macro F1', 'closed_macro_f1'],
                  ['Closed Accuracy', 'closed_accuracy'],
                  ['Macro Precision', 'closed_precision'],
                  ['Macro Recall', 'closed_recall'],
                  ['Confidence AUROC', 'confidence_auroc'],
                  ['Distance AUROC', 'distance_auroc'],
                  ['Unknown Recall (Conf)', 'unknown_recall_confidence'],
                  ['False Positive Rate', 'false_positive_rate_confidence'],
                ].map(([label, key]) => (
                  <tr key={key}>
                    <td className="py-2 text-[#93A49C] font-sans">{label}</td>
                    <td className="py-2 text-[#F3F7F5]">{res.baseline[key]}</td>
                    {res.stressed && (
                      <td
                        className={`py-2 ${
                          res.stressed[key] < res.baseline[key] ? 'text-[#F87171]' : 'text-[#34D399]'
                        }`}
                      >
                        {res.stressed[key]}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Confusion Matrix */}
          <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#93A49C]">
              Known-Class Confusion Matrix ({res.stressed ? 'Stressed' : 'Baseline'})
            </h3>
            {(() => {
              const cm = (res.stressed || res.baseline).confusion_matrix;
              return (
                <div className="overflow-x-auto">
                  <table className="text-[11px] font-mono border-collapse">
                    <thead>
                      <tr>
                        <th className="p-1.5 text-[#93A49C]">Truth \ Pred</th>
                        {cm.labels.map((l: string) => (
                          <th key={l} className="p-1.5 text-[#93A49C]">{l.slice(0, 8)}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {cm.matrix.map((row: number[], rIdx: number) => (
                        <tr key={rIdx}>
                          <td className="p-1.5 text-[#F3F7F5] font-semibold">{cm.labels[rIdx].slice(0, 8)}</td>
                          {row.map((val: number, cIdx: number) => (
                            <td
                              key={cIdx}
                              className={`p-1.5 text-center border border-[#24312C] ${
                                rIdx === cIdx ? 'bg-[#34D399]/15 text-[#34D399]' : val > 0 ? 'bg-[#F87171]/10 text-[#F87171]' : 'text-[#93A49C]/50'
                              }`}
                            >
                              {val}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              );
            })()}
          </div>
        </div>
      )}
    </div>
  );
};
