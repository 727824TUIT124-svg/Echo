import React from 'react';

const STYLES: Record<string, { bg: string; text: string; border: string; label: string }> = {
  KNOWN_SPECIES: {
    bg: 'bg-[#34D399]/10',
    text: 'text-[#34D399]',
    border: 'border-[#34D399]/30',
    label: 'KNOWN SPECIES',
  },
  UNFAMILIAR_BIOLOGICAL_CANDIDATE: {
    bg: 'bg-[#FBBF24]/10',
    text: 'text-[#FBBF24]',
    border: 'border-[#FBBF24]/30',
    label: 'UNFAMILIAR CANDIDATE',
  },
  ENVIRONMENTAL_NOISE: {
    bg: 'bg-[#22D3EE]/10',
    text: 'text-[#22D3EE]',
    border: 'border-[#22D3EE]/30',
    label: 'ENV INTERFERENCE',
  },
  AMBIGUOUS_OBSERVATION: {
    bg: 'bg-[#F87171]/10',
    text: 'text-[#F87171]',
    border: 'border-[#F87171]/30',
    label: 'AMBIGUOUS / REVIEW',
  },
  EMPTY_FRAME: {
    bg: 'bg-[#93A49C]/10',
    text: 'text-[#93A49C]',
    border: 'border-[#93A49C]/30',
    label: 'EMPTY FRAME',
  },
};

export const DecisionBadge: React.FC<{ decision: string }> = ({ decision }) => {
  const s = STYLES[decision] || STYLES.AMBIGUOUS_OBSERVATION;
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono font-medium border tracking-wide ${s.bg} ${s.text} ${s.border}`}
    >
      {s.label}
    </span>
  );
};
