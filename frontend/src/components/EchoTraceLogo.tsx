interface EchoTraceLogoProps {
  size?: number;
  animated?: boolean;
}

export function EchoTraceLogo({ size = 34, animated = false }: EchoTraceLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 48 48"
      fill="none"
      aria-hidden="true"
      style={{ display: 'block', flexShrink: 0 }}
    >
      <circle
        cx="24"
        cy="24"
        r="21"
        stroke="rgba(77, 224, 157, 0.28)"
        strokeWidth="1.2"
        strokeDasharray={animated ? '4 6' : undefined}
        style={animated ? { animation: 'spinSlow 18s linear infinite', transformOrigin: '24px 24px' } : undefined}
      />
      <circle
        cx="24"
        cy="24"
        r="15"
        stroke="rgba(77, 224, 157, 0.62)"
        strokeWidth="1.2"
      />
      <path
        d="M11 24H15L18 17L21.5 31L25.5 13L29 29L32 21L34.5 24H37"
        stroke="#6ef0b4"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="25.5" cy="13" r="1.8" fill="#f3b562" />
    </svg>
  );
}
