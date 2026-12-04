import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import CoverArt from "../components/CoverArt";
import Icon from "../components/Icons";
import SongTile from "../components/SongTile";
import { usePlayer } from "../player/PlayerContext";
import { GENRES, GENRE_COLORS, MOODS, MOOD_COLORS } from "../lib/palette";
import { fetchAllSongs } from "../lib/songs";

const STEPS = [
  { icon: "upload", title: "Upload", text: "Drop in a WAV, MP3, FLAC or OGG file. Nothing leaves your own server." },
  { icon: "mood", title: "Analyse", text: "A neural network reads the sound and finds its genre, its mood and its tags." },
  { icon: "sync", title: "Discover", text: "Browse by genre or mood and let similarity search choose what plays next." },
];

export default function HomePage() {
  const player = usePlayer();
  const [songs, setSongs] = useState(null);

  useEffect(() => {
    let cancelled = false;
    fetchAllSongs()
      .then((list) => {
        if (!cancelled) setSongs(list);
      })
      .catch(() => {
        if (!cancelled) setSongs([]);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const recent = [...(songs || [])]
    .sort((a, b) => String(b.added_at).localeCompare(String(a.added_at)))
    .slice(0, 8);

  return (
    <div className="page">
      <section className="hero">
        <div className="hero-text">
          <p className="eyebrow">Music Analysis Suite</p>
          <h1>Understand the music you love</h1>
          <p className="hero-sub">
            Upload a song and see its genre, its mood and the songs that sound like it. Then browse your catalogue
            the way it actually sounds.
          </p>
          <div className="hero-actions">
            <Link className="btn primary" to="/upload">
              Analyse a song
            </Link>
            <a className="btn ghost" href="#explore">
              Explore the catalogue
            </a>
          </div>
          <ul className="hero-stats">
            <li>
              <strong>{songs ? songs.length : "-"}</strong>
              <span>songs analysed</span>
            </li>
            <li>
              <strong>{GENRES.length}</strong>
              <span>genres</span>
            </li>
            <li>
              <strong>{MOODS.length}</strong>
              <span>moods</span>
            </li>
          </ul>
        </div>
        <div className="hero-art" aria-hidden="true">
          <CoverArt className="a" colors={GENRE_COLORS.rock} seed={3} />
          <CoverArt className="b" colors={GENRE_COLORS.jazz} seed={8} />
          <CoverArt className="c" colors={MOOD_COLORS["Calm/Relaxed"]} seed={5} />
          <CoverArt className="d" colors={GENRE_COLORS.pop} seed={11} />
        </div>
      </section>

      <section id="explore" className="section">
        <h2>Explore your catalogue</h2>
        <div className="category-grid">
          <Link to="/genres" className="category-card">
            <div className="mosaic" aria-hidden="true">
              {["rock", "jazz", "classical", "reggae"].map((g, i) => (
                <CoverArt key={g} colors={GENRE_COLORS[g]} seed={i + 2} />
              ))}
            </div>
            <div className="category-body">
              <h3>Browse by genre</h3>
              <p>Blues, jazz, rock and seven more. Choose one genre or mix several.</p>
              <span className="cta">
                Open genres <Icon name="arrow" size={18} />
              </span>
            </div>
          </Link>
          <Link to="/moods" className="category-card">
            <div className="mosaic" aria-hidden="true">
              {MOODS.map((m, i) => (
                <CoverArt key={m} colors={MOOD_COLORS[m]} seed={i + 6} />
              ))}
            </div>
            <div className="category-body">
              <h3>Browse by mood</h3>
              <p>Happy, calm, sad or tense. Find songs by how they feel.</p>
              <span className="cta">
                Open moods <Icon name="arrow" size={18} />
              </span>
            </div>
          </Link>
        </div>
      </section>

      <section className="section">
        <h2>Recently analysed</h2>
        {songs === null && <p className="muted">Loading...</p>}
        {songs && songs.length === 0 && (
          <div className="empty">
            <p>Your catalogue is empty, or the server is not running.</p>
            <Link className="btn primary" to="/upload">
              Upload your first song
            </Link>
          </div>
        )}
        <div className="grid">
          {recent.map((song, i) => (
            <SongTile
              key={song.song_id}
              song={song}
              active={player.current?.song_id === song.song_id}
              playing={player.playing}
              onPlay={() => player.playFromList(recent, i)}
            />
          ))}
        </div>
      </section>

      <section className="section">
        <h2>How it works</h2>
        <div className="steps">
          {STEPS.map((step) => (
            <div className="step" key={step.title}>
              <Icon name={step.icon} size={32} />
              <h3>{step.title}</h3>
              <p>{step.text}</p>
            </div>
          ))}
        </div>
      </section>

      <footer className="footer">Built with FastAPI, React, MERT embeddings and FAISS similarity search.</footer>
    </div>
  );
}