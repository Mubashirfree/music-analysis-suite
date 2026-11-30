import { useId } from "react";

// Generated album art. No real cover images exist for our songs, so every cover is a
// gradient picked from the song's genre or mood, with a pattern that depends on its id.
export default function CoverArt({ colors = ["#404040", "#737373"], seed = 0, className = "" }) {
  const gradient = `cg${useId().replace(/:/g, "")}`;
  const [a, b] = colors;
  const x = 20 + ((seed * 37) % 60);
  const y = 15 + ((seed * 53) % 40);
  const bars = [0, 1, 2, 3, 4].map((i) => 12 + ((seed * 7 + i * 17) % 34));
  return (
    <svg
      className={`cover ${className}`}
      viewBox="0 0 100 100"
      preserveAspectRatio="xMidYMid slice"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={gradient} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor={a} />
          <stop offset="1" stopColor={b} />
        </linearGradient>
      </defs>
      <rect width="100" height="100" fill={`url(#${gradient})`} />
      <circle cx={x} cy={y} r="34" fill="rgba(255,255,255,0.12)" />
      <circle cx={100 - x} cy={100 - y} r="24" fill="rgba(0,0,0,0.18)" />
      {bars.map((h, i) => (
        <rect key={i} x={22 + i * 13} y={90 - h} width="8" height={h} rx="4" fill="rgba(255,255,255,0.6)" />
      ))}
    </svg>
  );
}