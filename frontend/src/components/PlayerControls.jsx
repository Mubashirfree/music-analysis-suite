import Icon from "./Icons";
import { usePlayer } from "../player/PlayerContext";
import { formatTime } from "../lib/songs";

// Previous / play-pause / next buttons and the seek bar. Used by the bottom bar and the full player.
export default function PlayerControls({ large = false }) {
  const p = usePlayer();
  const size = large ? 30 : 20;
  const percent = p.duration ? (p.time / p.duration) * 100 : 0;
  return (
    <div className="pc">
      <div className={large ? "controls large" : "controls"}>
        <button className="ctl" onClick={p.prev} aria-label="Previous song">
          <Icon name="prev" size={size} />
        </button>
        <button className="ctl play" onClick={p.togglePlay} aria-label={p.playing ? "Pause" : "Play"}>
          <Icon name={p.playing ? "pause" : "play"} size={size} />
        </button>
        <button className="ctl" onClick={p.next} disabled={!p.upNext} aria-label="Next song">
          <Icon name="next" size={size} />
        </button>
      </div>
      <div className="seek">
        <span>{formatTime(p.time)}</span>
        <input
          type="range"
          min="0"
          max={p.duration || 0}
          step="0.5"
          value={Math.min(p.time, p.duration || 0)}
          onChange={(e) => p.seek(Number(e.target.value))}
          style={{ "--fill": `${percent}%` }}
          aria-label="Seek"
        />
        <span>{formatTime(p.duration)}</span>
      </div>
    </div>
  );
}