interface LogoProps {
  compact?: boolean;
}

export function Logo({ compact = false }: LogoProps) {
  return (
    <div className={`brand${compact ? " brand--compact" : ""}`}>
      <span className="brand-mark" aria-hidden="true">
        <svg fill="none" viewBox="0 0 28 28">
          <path
            d="M21.2 5.5C13.6 5.5 9.3 9.4 9.3 15c0 1.8.8 3.5.8 3.5s1.7-.8 3.5-.8c5.6 0 7.6-4 7.6-12.2Z"
            fill="currentColor"
          />
          <path
            d="M6.5 23c2.5-5 5.7-7.9 10.2-10.4"
            stroke="white"
            strokeLinecap="round"
            strokeWidth="1.8"
          />
        </svg>
      </span>
      <span className="brand-copy">
        <strong>MaízVision</strong>
        {!compact && <small>Clasificación de enfermedades</small>}
      </span>
    </div>
  );
}
