// A small square map of mood. Left to right is valence (sad to happy),
// bottom to top is arousal (calm to energetic). The dot is this song.
const SIZE = 240;
const clamp = (v) => Math.min(1, Math.max(0, v));

export default function MoodPlane({ valence, arousal }) {
  const x = clamp(valence) * SIZE;
  const y = (1 - clamp(arousal)) * SIZE; // the SVG y-axis points down, so flip it
  return (
    <svg
      viewBox={`0 0 ${SIZE} ${SIZE}`}
      className="plane"
      role="img"
      aria-label={`Valence ${valence.toFixed(2)}, arousal ${arousal.toFixed(2)}`}
    >
      <rect x="0" y="0" width={SIZE} height={SIZE} className="plane-bg" />
      <line x1={SIZE / 2} y1="0" x2={SIZE / 2} y2={SIZE} className="plane-axis" />
      <line x1="0" y1={SIZE / 2} x2={SIZE} y2={SIZE / 2} className="plane-axis" />
      <text x="8" y="16" className="plane-label">Angry/Tense</text>
      <text x={SIZE - 8} y="16" textAnchor="end" className="plane-label">Happy/Excited</text>
      <text x="8" y={SIZE - 8} className="plane-label">Sad/Depressed</text>
      <text x={SIZE - 8} y={SIZE - 8} textAnchor="end" className="plane-label">Calm/Relaxed</text>
      <circle cx={x} cy={y} r="7" className="plane-dot" />
    </svg>
  );
}