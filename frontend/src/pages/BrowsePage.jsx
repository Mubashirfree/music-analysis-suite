import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import ChipGroup from "../components/ChipGroup";
import Icon from "../components/Icons";
import SongTile from "../components/SongTile";
import { usePlayer } from "../player/PlayerContext";
import { GENRES, GENRE_COLORS, GENRE_LABELS, MOODS, MOOD_COLORS } from "../lib/palette";
import { fetchAllSongs, genreOf, moodOf } from "../lib/songs";

// One page serves both "by genre" and "by mood"; only this table differs.
const CONFIG = {
  genre: {
    title: "Browse by genre",
    blurb: "Choose one or more genres to see the songs the model recognised in them.",
    options: GENRES.map((g) => ({ value: g, label: GENRE_LABELS[g] })),
    valueOf: genreOf,
    colors: GENRE_COLORS,
  },
  mood: {
    title: "Browse by mood",
    blurb: "Choose one or more moods. Songs are placed by how positive and how energetic they sound.",
    options: MOODS.map((m) => ({ value: m, label: m })),
    valueOf: moodOf,
    colors: MOOD_COLORS,
  },
};

export default function BrowsePage({ kind }) {
  const cfg = CONFIG[kind];
  const player = usePlayer();
  const [params, setParams] = useSearchParams();
  const [songs, setSongs] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    fetchAllSongs()
      .then((list) => {
        if (!cancelled) setSongs(list);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // The chosen options live in the address (?pick=rock,jazz), so Back and a refresh keep them.
  const pick = params.get("pick") || "";
  const selected = useMemo(
    () => pick.split(",").filter((v) => cfg.options.some((o) => o.value === v)),
    [pick, cfg],
  );

  const counts = useMemo(() => {
    const result = {};
    (songs || []).forEach((song) => {
      const value = cfg.valueOf(song);
      if (value) result[value] = (result[value] || 0) + 1;
    });
    return result;
  }, [songs, cfg]);

  const shown = useMemo(
    () => (songs || []).filter((song) => selected.length === 0 || selected.includes(cfg.valueOf(song))),
    [songs, selected, cfg],
  );

  function toggle(value) {
    const next = selected.includes(value) ? selected.filter((v) => v !== value) : [...selected, value];
    setParams(next.length ? { pick: next.join(",") } : {}, { replace: true });
  }

  const heading = selected.length
    ? selected.map((v) => cfg.options.find((o) => o.value === v).label).join(" + ")
    : cfg.title;
  const banner = selected.length ? cfg.colors[selected[0]][0] : "#25422f";

  return (
    <div className="page">
      <header className="browse-head" style={{ "--hero-a": banner }}>
        <p className="eyebrow">{cfg.title}</p>
        <h1>{heading}</h1>
        <p className="hero-sub">{cfg.blurb}</p>
      </header>

      <div className="chip-bar">
        <ChipGroup
          label={cfg.title}
          options={cfg.options}
          selected={selected}
          counts={counts}
          onToggle={toggle}
          onClear={() => setParams({}, { replace: true })}
        />
      </div>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {!error && songs === null && <p className="muted">Loading...</p>}

      {songs && songs.length === 0 && (
        <div className="empty">
          <p>Your catalogue is empty.</p>
          <Link className="btn primary" to="/upload">
            Upload a song
          </Link>
        </div>
      )}

      {songs && songs.length > 0 && (
        <>
          <div className="toolbar">
            <p className="muted">
              {shown.length} {shown.length === 1 ? "song" : "songs"}
            </p>
            <button className="btn primary" disabled={shown.length === 0} onClick={() => player.playFromList(shown, 0)}>
              <Icon name="play" size={20} /> Play all
            </button>
          </div>
          {shown.length === 0 && <div className="empty">No songs match these choices yet.</div>}
          <div className="grid">
            {shown.map((song, i) => (
              <SongTile
                key={song.song_id}
                song={song}
                by={kind}
                active={player.current?.song_id === song.song_id}
                playing={player.playing}
                onPlay={() => player.playFromList(shown, i)}
              />
            ))}
          </div>
        </>
      )}
    </div>
  );
}