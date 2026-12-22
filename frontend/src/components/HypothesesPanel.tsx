import React from 'react';

const STATUS_COLORS: Record<string, string> = {
  supported: 'text-[#34D399] border-[#34D399]/30 bg-[#34D399]/10',
  plausible: 'text-[#FBBF24] border-[#FBBF24]/30 bg-[#FBBF24]/10',
  weak: 'text-[#93A49C] border-[#24312C] bg-[#151E1B]',
  contradicted: 'text-[#F87171] border-[#F87171]/30 bg-[#F87171]/10',
};

export const HypothesesPanel: React.FC<{ hypotheses: any[] }> = ({ hypotheses }) => {
  if (!hypotheses || hypotheses.length === 0) return null;

  return (
    <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-[#93A49C]">
          Competing Hypothesis Engine (H1–H7)
        </h3>
        <span className="text-[11px] font-mono text-[#93A49C]">Traceable Evidence</span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
        {hypotheses.map((h) => (
          <div
            key={h.code}
            className="rounded-md border border-[#24312C] bg-[#0B100F] p-3 space-y-2"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="text-xs font-mono font-semibold text-[#22D3EE]">{h.code}</span>
                <span className="text-xs font-medium text-[#F3F7F5]">{h.name}</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-xs font-mono-num text-[#93A49C]">
                  {(h.score * 100).toFixed(0)}%
                </span>
                <span
                  className={`px-1.5 py-0.5 rounded text-[10px] font-mono uppercase border ${
                    STATUS_COLORS[h.status] || STATUS_COLORS.weak
                  }`}
                >
                  {h.status}
                </span>
              </div>
            </div>

            {h.supporting_evidence?.length > 0 && (
              <ul className="space-y-0.5">
                {h.supporting_evidence.map((e: string, i: number) => (
                  <li key={i} className="text-[11px] text-[#34D399]/90 flex gap-1.5">
                    <span>+</span>
                    <span>{e}</span>
                  </li>
                ))}
              </ul>
            )}

            {h.opposing_evidence?.length > 0 && (
              <ul className="space-y-0.5">
                {h.opposing_evidence.map((e: string, i: number) => (
                  <li key={i} className="text-[11px] text-[#93A49C] flex gap-1.5">
                    <span>−</span>
                    <span>{e}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};
