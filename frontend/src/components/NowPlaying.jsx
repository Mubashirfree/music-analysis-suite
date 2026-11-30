import { useEffect } from "react";
import { Link } from "react-router-dom";
import CoverArt from "./CoverArt";
import Icon from "./Icons";
import PlayerControls from "./PlayerControls";
import { usePlayer } from "../player/PlayerContext";
import { colorsFor } from "../lib/palette";
import { prettyTitle, subtitle } from "../lib/songs";

// The full-screen player: the song on the left, songs found by similarity search on the right.
export default function NowPlaying() {
  const p = usePlayer();
  const { setExpanded } = p;
  const song = p.current;
  const open = p.expanded && Boolean(song);

  // Escape closes it, and the page behind it must not scroll while it is open.
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (event) => {
      if (event.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    const before = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = before;
    };
  }, [open, setExpanded]);

  if (!open) return null;
  const colors = colorsFor(song);

  return (
    <div className="np" role="dialog" aria-modal="true" aria-label="Now playing" style={{ "--np-a": colors[1] }}>
      <header className="np-top">
        <button className="ctl" onClick={() => setExpanded(false)} aria-label="Minimise the player">
          <Icon name="down" size={28} />
        </button>
        <span className="np-label">Now playing</span>
        <Link to={`/songs/${song.song_id}`} className="np-link" onClick={() => setExpanded(false)}>
          Song analysis
        </Link>
      </header>

      <div className="np-body">
        <section className="np-left" aria-label="Current song">
          <CoverArt colors={colors} seed={song.song_id} className="np-cover" />
          <div className="np-meta">
            <h2>{prettyTitle(song.filename)}</h2>
            <p>{subtitle(song)}</p>
          </div>
          <PlayerControls large />
          <div className="np-volume">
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
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={p.autoplay}
            className={p.autoplay ? "switch on" : "switch"}
            onClick={() => p.setAutoplay(!p.autoplay)}
          >
            <span className="track">
              <span className="knob" />
            </span>
            <span className="switch-text">
              <Icon name="sync" size={18} /> Keep playing similar songs
            </span>
          </button>
        </section>

        <section className="np-right" aria-label="Recommended songs">
          <h3>Recommended songs</h3>
          <p className="muted small">Found by comparing how each song sounds to this one.</p>
          {p.recsLoading && <p className="muted">Finding similar songs...</p>}
          {!p.recsLoading && p.recs.length === 0 && (
            <p className="muted">No other songs in your catalogue yet. Analyse or import more songs to get recommendations.</p>
          )}
          <ol className="rec-list">
            {p.recs.map((rec, i) => (
              <li key={rec.song_id}>
                <button
                  className={rec.song_id === p.upNext?.song_id ? "rec up" : "rec"}
                  onClick={() => p.playFromList(p.recs, i)}
                >
                  <CoverArt colors={colorsFor(rec)} seed={rec.song_id} className="rec-cover" />
                  <span className="rec-text">
                    <strong>{prettyTitle(rec.filename)}</strong>
                    <small>{subtitle(rec)}</small>
                  </span>
                  {rec.song_id === p.upNext?.song_id && <span className="badge">Up next</span>}
                  <span className="rec-score">{Math.max(0, Math.round(rec.score * 100))}%</span>
                </button>
              </li>
            ))}
          </ol>
          {p.libraryCount > 0 && (
            <p className="muted small">
              {p.libraryCount} more similar {p.libraryCount === 1 ? "song is" : "songs are"} in the research library.
              The audio is not stored here, so it cannot be played.
            </p>
          )}
        </section>
      </div>
    </div>
  );
}