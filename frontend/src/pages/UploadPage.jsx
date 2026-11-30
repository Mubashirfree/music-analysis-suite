import { useRef, useState } from "react";
import { Link } from "react-router-dom";
import { uploadSong } from "../api";
import Icon from "../components/Icons";
import SongCard from "../components/SongCard";
import { usePlayer } from "../player/PlayerContext";

const MAX_BYTES = 50 * 1024 * 1024; // the server enforces the same limit
const ACCEPT = ".wav,.mp3,.flac,.ogg,audio/*";

export default function UploadPage() {
  const player = usePlayer();
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [song, setSong] = useState(null);
  const [dragging, setDragging] = useState(false);

  function choose(chosen) {
    setSong(null);
    if (chosen && chosen.size > MAX_BYTES) {
      setFile(null);
      setError("That file is larger than 50 MB.");
      return;
    }
    setError("");
    setFile(chosen || null);
  }

  function handleDrop(event) {
    event.preventDefault();
    setDragging(false);
    choose(event.dataTransfer.files[0]);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!file) return;
    setBusy(true);
    setError("");
    setSong(null);
    try {
      setSong(await uploadSong(file));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="page narrow">
      <h1 className="page-title">Upload a song</h1>
      <p className="muted">
        WAV, MP3, FLAC or OGG, up to 50 MB. The first analysis after the server starts can take a minute while the
        models load.
      </p>

      <form onSubmit={handleSubmit}>
        <div
          className={dragging ? "dropzone drag" : "dropzone"}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
        >
          <Icon name="upload" size={48} />
          {file ? (
            <p className="file-name">{file.name}</p>
          ) : (
            <p>Drag an audio file here</p>
          )}
          <button type="button" className="btn ghost" onClick={() => inputRef.current.click()}>
            {file ? "Choose another file" : "Choose a file"}
          </button>
          <input
            ref={inputRef}
            className="visually-hidden"
            type="file"
            accept={ACCEPT}
            onChange={(e) => choose(e.target.files[0])}
            tabIndex={-1}
          />
        </div>
        <div className="upload-actions">
          <button type="submit" className="btn primary" disabled={!file || busy}>
            {busy ? "Analysing..." : "Analyse"}
          </button>
          {busy && <span className="spinner" role="status" aria-label="Analysing" />}
        </div>
      </form>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {song && (
        <>
          <SongCard song={song} />
          <div className="upload-actions">
            <button className="btn primary" onClick={() => player.playFromList([song], 0)}>
              <Icon name="play" size={20} /> Play now
            </button>
            <Link className="btn ghost" to={`/songs/${song.song_id}`}>
              Open details
            </Link>
          </div>
        </>
      )}
    </div>
  );
}