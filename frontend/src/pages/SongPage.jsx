import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { addTag, deleteSong, getSong, similarTo } from "../api";
import CoverArt from "../components/CoverArt";
import Icon from "../components/Icons";
import MoodPlane from "../components/MoodPlane";
import SongCard from "../components/SongCard";
import { usePlayer } from "../player/PlayerContext";
import { colorsFor } from "../lib/palette";
import { prettyTitle, subtitle } from "../lib/songs";

export default function SongPage() {
  const id = Number(useParams().id);
  const navigate = useNavigate();
  const player = usePlayer();
  const [song, setSong] = useState(null);
  const [similar, setSimilar] = useState(null);
  const [error, setError] = useState("");
  const [tagName, setTagName] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setSong(null);
    setSimilar(null);
    setError("");
    getSong(id)
      .then((data) => {
        if (!cancelled) setSong(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      });
    similarTo(id)
      .then((data) => {
        if (!cancelled) setSimilar(data);
      })
      .catch(() => {
        if (!cancelled) setSimilar([]);
      });
    return () => {
      cancelled = true;
    };
  }, [id]);

  async function handleAddTag(event) {
    event.preventDefault();
    const name = tagName.trim();
    if (!name) return;
    setBusy(true);
    setError("");
    try {
      await addTag(id, name);
      setSong(await getSong(id));
      setTagName("");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete() {
    if (!window.confirm(`Delete "${song.filename}"? This cannot be undone.`)) return;
    setBusy(true);
    setError("");
    try {
      await deleteSong(id);
      navigate("/");
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  }

  const colors = song ? colorsFor(song) : ["#25422f", "#121212"];

  return (
    <div className="page">
      <button className="back" onClick={() => navigate(-1)}>
        <Icon name="back" size={20} /> Back
      </button>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {!song && !error && <p className="muted">Loading...</p>}

      {song && (
        <>
          <header className="song-hero" style={{ "--hero-a": colors[0] }}>
            <CoverArt colors={colors} seed={song.song_id} className="song-hero-cover" />
            <div>
              <p className="eyebrow">Song</p>
              <h1>{prettyTitle(song.filename)}</h1>
              <p className="hero-sub">{subtitle(song)}</p>
              <button className="btn primary" onClick={() => player.playFromList([song], 0)}>
                <Icon name="play" size={20} /> Play
              </button>
            </div>
          </header>

          <div className="detail-grid">
            <div>
              <SongCard song={song} />
              {song.mood && (
                <div className="card">
                  <h3>Mood plane</h3>
                  <MoodPlane valence={song.mood.valence} arousal={song.mood.arousal} />
                  <p className="muted small">
                    Left to right: valence (sad to happy). Bottom to top: arousal (calm to energetic).
                  </p>
                </div>
              )}
            </div>

            <div>
              <div className="card">
                <h3>Add a tag</h3>
                <form onSubmit={handleAddTag} className="tag-form">
                  <input
                    className="field"
                    placeholder="e.g. workout"
                    maxLength={40}
                    value={tagName}
                    onChange={(e) => setTagName(e.target.value)}
                    aria-label="Tag name"
                  />
                  <button type="submit" className="btn primary" disabled={busy || !tagName.trim()}>
                    Add
                  </button>
                </form>
              </div>

              <div className="card">
                <h3>Similar songs</h3>
                {similar === null && <p className="muted">Searching...</p>}
                {similar && similar.length === 0 && <p className="muted">No similar songs found.</p>}
                <ul className="similar-list">
                  {(similar || []).map((item) => {
                    const score = item.score.toFixed(2);
                    if (item.source === "catalogue" && item.song) {
                      return (
                        <li key={`song_${item.song.song_id}`}>
                          <Link className="link" to={`/songs/${item.song.song_id}`}>
                            {prettyTitle(item.song.filename)}
                          </Link>
                          <span className="muted small">your catalogue · similarity {score}</span>
                        </li>
                      );
                    }
                    const label = item.info?.genre ?? item.info?.mood ?? "";
                    return (
                      <li key={item.uid}>
                        <span>{item.uid}</span>
                        <span className="muted small">
                          {[item.info?.dataset, label].filter(Boolean).join(" · ")} · similarity {score}
                        </span>
                      </li>
                    );
                  })}
                </ul>
              </div>

              <button className="btn danger" onClick={handleDelete} disabled={busy}>
                Delete this song
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}