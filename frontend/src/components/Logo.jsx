// Brand mark: rounded violet→teal tile with a soft audio waveform.
function Logo({ size = 40 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true" className="logoMark">
      <defs>
        <linearGradient id="logoGradient" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#7C6CF7" />
          <stop offset="0.55" stopColor="#5B8DEF" />
          <stop offset="1" stopColor="#45CFB2" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" rx="18" fill="url(#logoGradient)" />
      <g fill="#fff">
        <rect x="14" y="27" width="5" height="10" rx="2.5" />
        <rect x="22.5" y="20" width="5" height="24" rx="2.5" />
        <rect x="31" y="14" width="5" height="36" rx="2.5" opacity="0.95" />
        <rect x="39.5" y="22" width="5" height="20" rx="2.5" />
        <rect x="48" y="28" width="3" height="8" rx="1.5" opacity="0.8" />
      </g>
    </svg>
  );
}

export default Logo;
