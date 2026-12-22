import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { CheckCircle2, Download, FolderSearch, ShieldAlert } from 'lucide-react';
import { api } from '../api/client';
import { HypothesesPanel } from '../components/HypothesesPanel';
import { DecisionBadge } from '../components/DecisionBadge';

export const InvestigationsPage: React.FC = () => {
  const qc = useQueryClient();
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [verifyLabel, setVerifyLabel] = useState('');
  const [sciName, setSciName] = useState('');
  const [notes, setNotes] = useState('');
  const [feedback, setFeedback] = useState<string | null>(null);

  const { data: cases = [] } = useQuery({
    queryKey: ['investigations'],
    queryFn: () => api.investigations(),
  });

  const activeId = selectedId ?? cases[0]?.id ?? null;

  const { data: activeCase } = useQuery({
    queryKey: ['investigation', activeId],
    queryFn: () => api.investigation(activeId!),
    enabled: activeId !== null,
  });

  const verifyMutation = useMutation({
    mutationFn: (payload: Record<string, any>) => api.verifyInvestigation(activeId!, payload),
    onSuccess: (res) => {
      qc.invalidateQueries({ queryKey: ['investigations'] });
      qc.invalidateQueries({ queryKey: ['investigation', activeId] });
      qc.invalidateQueries({ queryKey: ['species'] });
      setFeedback(
        res.matching_historical_records?.length
          ? `Verified! Discovery Memory found ${res.matching_historical_records.length} matching historical record(s).`
          : `Case updated (${res.status}).`
      );
      setVerifyLabel('');
      setSciName('');
      setNotes('');
    },
  });

  const exportCase = () => {
    if (!activeCase) return;
    const blob = new Blob([JSON.stringify(activeCase, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${activeCase.case_code}_report.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      {/* Left: Case Queue */}
      <div className="lg:col-span-4 rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-[#F3F7F5]">Investigation Cases</h2>
          <span className="text-xs font-mono text-[#93A49C]">{cases.length} total</span>
        </div>

        {cases.length === 0 ? (
          <div className="py-12 text-center text-xs text-[#93A49C] border border-dashed border-[#24312C] rounded">
            <FolderSearch className="w-6 h-6 mx-auto mb-2 text-[#93A49C]" />
            No unfamiliar investigation cases yet.
          </div>
        ) : (
          <div className="space-y-2 max-h-[600px] overflow-y-auto">
            {cases.map((c: any) => (
              <button
                key={c.id}
                onClick={() => {
                  setSelectedId(c.id);
                  setFeedback(null);
                }}
                className={`w-full text-left p-3 rounded-md border transition-colors cursor-pointer ${
                  activeId === c.id
                    ? 'bg-[#151E1B] border-[#FBBF24]'
                    : 'bg-[#0B100F] border-[#24312C] hover:border-[#FBBF24]/50'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-semibold text-[#FBBF24]">{c.case_code}</span>
                  <span className="font-mono-num text-[11px] text-[#F3F7F5]">
                    Priority {(c.priority_score * 100).toFixed(0)}
                  </span>
                </div>
                <div className="text-xs font-medium text-[#F3F7F5] mt-1">{c.title}</div>
                <div className="text-[11px] text-[#93A49C] mt-1 flex items-center justify-between">
                  <span>{c.occurrence_count} detection(s)</span>
                  <span className="uppercase font-mono">{c.status}</span>
                </div>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Right: Case Detail & Expert Verification */}
      <div className="lg:col-span-8 space-y-4">
        {!activeCase ? (
          <div className="rounded-lg border border-dashed border-[#24312C] bg-[#101715] p-12 text-center text-xs text-[#93A49C]">
            Select an investigation case to review evidence, priority breakdown, and expert actions.
          </div>
        ) : (
          <>
            {feedback && (
              <div className="rounded border border-[#34D399]/40 bg-[#34D399]/10 px-4 py-2.5 text-xs text-[#34D399]">
                {feedback}
              </div>
            )}

            <div className="rounded-lg border border-[#24312C] bg-[#101715] p-5 space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-sm font-semibold text-[#FBBF24]">
                      {activeCase.case_code}
                    </span>
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono uppercase bg-[#151E1B] border border-[#24312C] text-[#F3F7F5]">
                      {activeCase.status}
                    </span>
                  </div>
                  <h2 className="text-base font-semibold text-[#F3F7F5] mt-1">{activeCase.title}</h2>
                  <p className="text-xs text-[#93A49C] mt-0.5">
                    Nearest known reference: <span className="font-mono text-[#F3F7F5]">{activeCase.nearest_reference || 'None'}</span> ·
                    Stations: {activeCase.stations?.length ? activeCase.stations.join(', ') : 'Unspecified'}
                  </p>
                </div>
                <button
                  onClick={exportCase}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-xs text-[#F3F7F5] hover:border-[#34D399]/50 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export Report
                </button>
              </div>

              {/* Priority Heuristic Breakdown */}
              {activeCase.priority_breakdown && (
                <div className="p-3 rounded bg-[#0B100F] border border-[#24312C] space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-[#F3F7F5]">
                      Investigation Priority Heuristic: {(activeCase.priority_score * 100).toFixed(1)} / 100
                    </span>
                    <span className="text-[10px] text-[#93A49C] italic">
                      Not a probability of discovering a new species
                    </span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-[11px]">
                    {Object.entries(activeCase.priority_breakdown.breakdown || {}).map(([k, v]: [string, any]) => (
                      <div key={k} className="p-2 rounded bg-[#101715] border border-[#24312C]">
                        <div className="text-[#93A49C] capitalize">{k.replace(/_/g, ' ')}</div>
                        <div className="font-mono-num text-[#F3F7F5] mt-0.5">
                          {(v.value * 100).toFixed(0)}% <span className="text-[#93A49C]">(w={(v.weight * 100).toFixed(0)}%)</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Expert Verification Controls */}
              <div className="pt-3 border-t border-[#24312C] space-y-3">
                <div className="text-xs font-semibold uppercase tracking-wider text-[#93A49C]">
                  Expert Review & Discovery Memory Actions
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
                  <input
                    placeholder="Verified species/category name"
                    value={verifyLabel}
                    onChange={(e) => setVerifyLabel(e.target.value)}
                    className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5]"
                  />
                  <input
                    placeholder="Scientific name (optional)"
                    value={sciName}
                    onChange={(e) => setSciName(e.target.value)}
                    className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5]"
                  />
                  <input
                    placeholder="Expert notes"
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5]"
                  />
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    onClick={() =>
                      verifyMutation.mutate({
                        action: 'verify_species',
                        verified_label: verifyLabel,
                        scientific_name: sciName || undefined,
                        notes: notes || undefined,
                      })
                    }
                    disabled={!verifyLabel || verifyMutation.isPending}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#34D399] text-[#080C0B] text-xs font-semibold disabled:opacity-40 cursor-pointer"
                  >
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Verify & Add to Reference Library
                  </button>
                  <button
                    onClick={() =>
                      verifyMutation.mutate({
                        action: 'mark_interference',
                        interference_category: verifyLabel || 'environmental_interference',
                        notes: notes || undefined,
                      })
                    }
                    disabled={verifyMutation.isPending}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#151E1B] border border-[#22D3EE]/50 text-[#22D3EE] text-xs font-semibold cursor-pointer"
                  >
                    <ShieldAlert className="w-3.5 h-3.5" />
                    Mark as Interference (Negative Memory)
                  </button>
                </div>
              </div>
            </div>

            <HypothesesPanel hypotheses={activeCase.competing_hypotheses || []} />

            {/* Linked Observations */}
            <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[#93A49C]">
                Linked Observations ({activeCase.observations?.length || 0})
              </h3>
              <div className="space-y-2">
                {activeCase.observations?.map((o: any) => (
                  <div
                    key={o.id}
                    className="p-2.5 rounded bg-[#0B100F] border border-[#24312C] flex items-center justify-between text-xs"
                  >
                    <div>
                      <span className="font-mono text-[#22D3EE]">{o.observation_code}</span>
                      <span className="ml-2 text-[#F3F7F5]">{o.source_file}</span>
                      <span className="ml-2 text-[#93A49C]">
                        score {o.model_score?.toFixed(3)} · novelty {o.novelty_score?.toFixed(3)}
                      </span>
                    </div>
                    <DecisionBadge decision={o.decision} />
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
};
