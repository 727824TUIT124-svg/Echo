import React from 'react';
import { ShieldAlert, CheckCircle2, AlertTriangle, Sparkles } from 'lucide-react';
import { DecisionBadge } from './DecisionBadge';

interface ChallengePanelProps {
  challenge: any;
  loading?: boolean;
  onRunChallenge?: () => void;
}

export const ChallengePanel: React.FC<ChallengePanelProps> = ({
  challenge,
  loading,
  onRunChallenge,
}) => {
  if (!challenge) {
    return (
      <div className="rounded-lg border border-[#24312C] bg-[#101715] p-5 flex items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-sm font-semibold text-[#F3F7F5]">
            <Sparkles className="w-4 h-4 text-[#22D3EE]" />
            Challenge Prediction (Counterfactual Stability Test)
          </div>
          <p className="text-xs text-[#93A49C] mt-1">
            Actively test whether this prediction holds under noise reduction, segment isolation, subject cropping, or exposure normalization.
          </p>
        </div>
        {onRunChallenge && (
          <button
            onClick={onRunChallenge}
            disabled={loading}
            className="shrink-0 px-4 py-2 rounded-md bg-[#151E1B] border border-[#22D3EE]/50 text-[#22D3EE] text-xs font-semibold hover:bg-[#22D3EE]/10 disabled:opacity-50 transition-colors cursor-pointer"
          >
            {loading ? 'Running Counterfactuals...' : 'Challenge Prediction'}
          </button>
        )}
      </div>
    );
  }

  const verdictMeta =
    challenge.verdict === 'supported'
      ? { icon: CheckCircle2, color: 'text-[#34D399]', label: 'PREDICTION SUPPORTED' }
      : challenge.verdict === 'uncertain'
      ? { icon: AlertTriangle, color: 'text-[#FBBF24]', label: 'UNCERTAIN UNDER TRANSFORMS' }
      : { icon: ShieldAlert, color: 'text-[#F87171]', label: 'REQUIRES INVESTIGATION' };

  const VerdictIcon = verdictMeta.icon;

  return (
    <div className="rounded-lg border border-[#24312C] bg-[#101715] overflow-hidden">
      <div className="px-4 py-3 border-b border-[#24312C] bg-[#151E1B] flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <VerdictIcon className={`w-4 h-4 ${verdictMeta.color}`} />
          <span className={`text-xs font-mono font-semibold ${verdictMeta.color}`}>
            {verdictMeta.label}
          </span>
          <span className="text-xs font-mono text-[#93A49C]">
            · Stability {(challenge.stability_score * 100).toFixed(0)}%
          </span>
        </div>
        {onRunChallenge && (
          <button
            onClick={onRunChallenge}
            disabled={loading}
            className="px-2.5 py-1 rounded border border-[#24312C] text-[11px] text-[#93A49C] hover:text-[#F3F7F5] hover:bg-[#101715] transition-colors cursor-pointer"
          >
            {loading ? 'Re-running...' : 'Re-run Challenge'}
          </button>
        )}
      </div>

      <div className="p-4 space-y-3">
        <p className="text-xs text-[#F3F7F5] leading-relaxed">{challenge.explanation}</p>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-[#24312C] text-[#93A49C] font-mono text-[11px]">
                <th className="py-2 pr-3 font-medium">Variant</th>
                <th className="py-2 pr-3 font-medium">Decision</th>
                <th className="py-2 pr-3 font-medium">Top Class</th>
                <th className="py-2 pr-3 font-medium">Model Score</th>
                <th className="py-2 pr-3 font-medium">Centroid Dist</th>
                <th className="py-2 font-medium">Consistency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#24312C]/60">
              {challenge.variants?.map((v: any, idx: number) => (
                <tr key={idx} className="hover:bg-[#151E1B]/60">
                  <td className="py-2.5 pr-3">
                    <div className="font-medium text-[#F3F7F5]">{v.variant_name}</div>
                    <div className="text-[11px] text-[#93A49C]">{v.description}</div>
                  </td>
                  <td className="py-2.5 pr-3">
                    <DecisionBadge decision={v.decision} />
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-[#F3F7F5]">{v.predicted_category}</td>
                  <td className="py-2.5 pr-3 font-mono-num text-[#F3F7F5]">
                    {Number(v.model_score).toFixed(4)}
                  </td>
                  <td className="py-2.5 pr-3 font-mono-num text-[#93A49C]">
                    {Number(v.distance_to_centroid).toFixed(4)}
                  </td>
                  <td className="py-2.5">
                    <span
                      className={`text-[11px] font-mono ${
                        v.matches_original ? 'text-[#34D399]' : 'text-[#F87171]'
                      }`}
                    >
                      {v.matches_original ? 'CONSISTENT' : 'SHIFTED'}
                    </span>
                    {v.notes && <div className="text-[10px] text-[#93A49C]">{v.notes}</div>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="text-[11px] text-[#93A49C] italic">
          Note: Counterfactual tests provide diagnostic stability evidence, not definitive taxonomic proof.
        </p>
      </div>
    </div>
  );
};
