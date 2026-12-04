import CoverArt from "./CoverArt";
import Icon from "./Icons";
import PlayerControls from "./PlayerControls";
import { usePlayer } from "../player/PlayerContext";
import { colorsFor } from "../lib/palette";
import { prettyTitle, subtitle } from "../lib/songs";

// The mini player fixed to the bottom of every page once a song has been chosen.
export default function PlayerBar() {
  const p = usePlayer();
  const song = p.current;
  if (!song) return null;
  const percent = p.duration ? (p.time / p.duration) * 100 : 0;
  return (
    <footer className="playerbar" aria-label="Player">
      <div className="pb-progress-mobile" style={{ width: `${percent}%` }} />
      <button className="pb-info" onClick={() => p.setExpanded(true)} aria-label="Open the full player">
        <CoverArt colors={colorsFor(song)} seed={song.song_id} className="pb-cover" />
        <span className="pb-text">
          <strong>{prettyTitle(song.filename)}</strong>
          <small>{subtitle(song)}</small>
        </span>
      </button>
      <div className="pb-center">
        <PlayerControls />
      </div>
      <div className="pb-right">
        <Icon name="volume" size={20} />
        <input
          type="range"
          min="0"
          max="1"
          step="0.01"
          value={p.volume}
          onChange={(e) => p.setVolume(Number(e.target.value))}
          style={{ "--fill": `${p.volume * 100}%` }}
          aria-label="Volume"
        />
        <button className="ctl" onClick={() => p.setExpanded(true)} aria-label="Open the full player">
          <Icon name="up" />
        </button>
      </div>
    </footer>
  );
}