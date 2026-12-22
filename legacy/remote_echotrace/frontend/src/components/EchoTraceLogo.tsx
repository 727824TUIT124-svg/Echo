import React from 'react';

export const EchoTraceLogo: React.FC<{ className?: string }> = ({ className = 'w-7 h-7' }) => (
  <svg
    viewBox="0 0 36 36"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    aria-label="EchoTrace Logo"
  >
    {/* Subtle outer leaf / canopy contour */}
    <path
      d="M18 3C10.5 3 5 9.2 5 17.5C5 25.8 10.8 32 18 33C25.2 32 31 25.8 31 17.5C31 9.2 25.5 3 18 3Z"
      stroke="#24312C"
      strokeWidth="1.5"
      fill="#101715"
    />
    {/* Fingerprint / biological trace arcs */}
    <path
      d="M11 14.5C11 10.8 14.1 8 18 8C21.9 8 25 10.8 25 14.5"
      stroke="#34D399"
      strokeOpacity="0.45"
      strokeWidth="1.4"
      strokeLinecap="round"
    />
    <path
      d="M13 24.5C14.4 26.2 16.1 27 18 27C19.9 27 21.6 26.2 23 24.5"
      stroke="#22D3EE"
      strokeOpacity="0.45"
      strokeWidth="1.4"
      strokeLinecap="round"
    />
    {/* Acoustic waveform */}
    <path
      d="M9.5 18H12.5L14.5 13L17 23.5L19.5 11.5L21.5 21L23.5 16.5L26.5 18"
      stroke="#34D399"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
    {/* Leaf midrib accent */}
    <circle cx="18" cy="5.5" r="1.2" fill="#22D3EE" />
  </svg>
);
