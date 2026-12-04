import { useRef, useState } from "react";
import { Link } from "react-router-dom";
import { uploadSong } from "../api";
import Icon from "../components/Icons";
import SongCard from "../components/SongCard";
import { subtitle } from "../lib/songs";
import { usePlayer } from "../player/PlayerContext";

const MAX_BYTES = 50 * 1024 * 1024; // the server enforces the same limit
const ACCEPT = ".wav,.mp3,.flac,.ogg,audio/*";
const ALLOWED_EXT = /\.(wav|mp3|flac|ogg)$/i;

function fileKey(file) {
  return `${file.name}:${file.size}:${file.lastModified}`;
}

function formatSize(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function readEntryFiles(entry) {
  if (entry.isFile) {
    return new Promise((resolve) => entry.file((f) => resolve([f]), () => resolve([])));
  }
  if (!entry.isDirectory) return [];
  const reader = entry.createReader();
  const entries = [];
  // readEntries returns batches of up to ~100 items until it yields an empty array.
  while (true) {
    const batch = await new Promise((resolve) => reader.readEntries(resolve, () => resolve([])));
    if (!batch.length) break;
    entries.push(...batch);
  }
  const nested = await Promise.all(entries.map(readEntryFiles));
  return nested.flat();
}

async function collectDroppedFiles(dataTransfer) {
  const items = Array.from(dataTransfer.items || []);
  const entries = items.map((item) => item.webkitGetAsEntry?.()).filter(Boolean);
  if (entries.length > 0 && entries.some((e) => e.isDirectory)) {
    const nested = await Promise.all(entries.map(readEntryFiles));
    return nested.flat();
  }
  return Array.from(dataTransfer.files || []);
}

export default function UploadPage() {
  const player = usePlayer();
  const inputRef = useRef(null);
  const folderInputRef = useRef(null);
  const stopRef = useRef(false);

  const [queue, setQueue] = useState([]);
  const [busy, setBusy] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [notice, setNotice] = useState("");
  const [dragging, setDragging] = useState(false);

  function addFiles(rawFiles) {
    if (busy) return;
    const all = Array.from(rawFiles || []);
    const audio = all.filter((f) => ALLOWED_EXT.test(f.name));
    if (audio.length === 0) {
      if (all.length > 0) setNotice("No supported audio files found (use WAV, MP3, FLAC, or OGG).");
      return;
    }
    const skippedUnsupported = all.length - audio.length;
    setNotice(
      skippedUnsupported > 0
        ? `Ignored ${skippedUnsupported} non-audio ${skippedUnsupported === 1 ? "file" : "files"}.`
        : ""
    );

    setQueue((prev) => {
      // Start fresh if the previous batch already finished; otherwise append new files.
      const base = prev.some((item) => item.status === "pending") ? prev : [];
      const seen = new Set(base.map((item) => item.id));
      const added = [];
      for (const file of audio) {
        const id = fileKey(file);
        if (seen.has(id)) continue;
        seen.add(id);
        added.push(
          file.size > MAX_BYTES
            ? { id, file, status: "error", error: "Larger than 50 MB.", song: null }
            : { id, file, status: "pending", error: "", song: null }
        );
      }
      return [...base, ...added];
    });
  }

  async function handleDrop(event) {
    event.preventDefault();
    setDragging(false);
    if (busy) return;
    const files = await collectDroppedFiles(event.dataTransfer);
    addFiles(files);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (busy) return;
    const toProcess = queue.filter((item) => item.status === "pending");
    if (toProcess.length === 0) return;

    stopRef.current = false;
    setStopping(false);
    setBusy(true);
    setNotice("");

    for (const target of toProcess) {
      if (stopRef.current) break;

      setQueue((prev) =>
        prev.map((item) => (item.id === target.id ? { ...item, status: "uploading", error: "" } : item))
      );

      try {
        const song = await uploadSong(target.file);
        setQueue((prev) =>
          prev.map((item) => (item.id === target.id ? { ...item, status: "done", song, error: "" } : item))
        );
      } catch (err) {
        setQueue((prev) =>
          prev.map((item) =>
            item.id === target.id ? { ...item, status: "error", error: err.message } : item
          )
        );
      }
    }

    setBusy(false);
    setStopping(false);
  }

  function handleStop() {
    stopRef.current = true;
    setStopping(true);
  }

  function removeItem(id) {
    if (busy) return;
    setQueue((prev) => prev.filter((item) => item.id !== id));
  }

  function clearQueue() {
    if (busy) return;
    setQueue([]);
    setNotice("");
  }

  const pendingCount = queue.filter((i) => i.status === "pending").length;
  const doneItems = queue.filter((i) => i.status === "done");
  const errorCount = queue.filter((i) => i.status === "error").length;
  const activeItem = queue.find((i) => i.status === "uploading");
  const completedCount = doneItems.length + errorCount;
  const totalCount = queue.length;
  const progressPercent = totalCount > 0 ? Math.round((completedCount / totalCount) * 100) : 0;
  const doneSongs = doneItems.map((i) => i.song);

  return (
    <div className="page narrow">
      <h1 className="page-title">Upload songs</h1>
      <p className="muted">
        WAV, MP3, FLAC or OGG, up to 50 MB each. Drop multiple files or a whole folder—songs are analysed one by one
        and added to the catalogue as they finish.
      </p>

      <form onSubmit={handleSubmit}>
        <div
          className={dragging ? "dropzone drag" : "dropzone"}
          onDragOver={(e) => {
            e.preventDefault();
            if (!busy) setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
        >
          <Icon name="upload" size={48} />
          {totalCount > 0 ? (
            <p className="file-name">
              {totalCount} {totalCount === 1 ? "song" : "songs"} selected
            </p>
          ) : (
            <p>Drag audio files or a music folder here</p>
          )}
          <div className="upload-picker-buttons">
            <button
              type="button"
              className="btn ghost"
              disabled={busy}
              onClick={() => inputRef.current.click()}
            >
              Choose files
            </button>
            <button
              type="button"
              className="btn ghost"
              disabled={busy}
              onClick={() => folderInputRef.current.click()}
            >
              Choose folder
            </button>
          </div>
          <input
            ref={inputRef}
            className="visually-hidden"
            type="file"
            accept={ACCEPT}
            multiple
            onChange={(e) => {
              addFiles(e.target.files);
              e.target.value = "";
            }}
            tabIndex={-1}
          />
          <input
            ref={folderInputRef}
            className="visually-hidden"
            type="file"
            accept={ACCEPT}
            multiple
            webkitdirectory=""
            directory=""
            onChange={(e) => {
              addFiles(e.target.files);
              e.target.value = "";
            }}
            tabIndex={-1}
          />
        </div>

        <div className="upload-actions">
          <button type="submit" className="btn primary" disabled={pendingCount === 0 || busy}>
            {busy
              ? "Analysing..."
              : pendingCount > 1
                ? `Analyse ${pendingCount} songs`
                : "Analyse"}
          </button>
          {busy && (
            <>
              <button type="button" className="btn ghost" onClick={handleStop} disabled={stopping}>
                {stopping ? "Stopping after current..." : "Stop"}
              </button>
              <span className="spinner" role="status" aria-label="Analysing" />
            </>
          )}
          {!busy && totalCount > 0 && (
            <button type="button" className="btn ghost" onClick={clearQueue}>
              Clear
            </button>
          )}
        </div>
      </form>

      {notice && (
        <p className="muted small" role="status">
          {notice}
        </p>
      )}

      {totalCount > 0 && (
        <section className="card" aria-label="Upload queue">
          <div className="queue-header">
            <div>
              <h2>
                {busy && activeItem
                  ? `Analysing ${completedCount + 1} of ${totalCount}: ${activeItem.file.name}`
                  : `${doneItems.length} of ${totalCount} added to catalogue`}
              </h2>
              {busy && (
                <p className="muted small">
                  Keep this tab open until the queue finishes. Each song is saved as soon as it completes.
                </p>
              )}
              {!busy && errorCount > 0 && (
                <p className="error small">
                  {errorCount} {errorCount === 1 ? "file" : "files"} failed or exceeded 50 MB.
                </p>
              )}
            </div>
            {doneSongs.length > 0 && (
              <button
                type="button"
                className="btn primary"
                onClick={() => player.playFromList(doneSongs, 0)}
              >
                <Icon name="play" size={20} /> Play {doneSongs.length === 1 ? "song" : "added"}
              </button>
            )}
          </div>

          <div className="bar-track queue-progress" aria-hidden="true">
            <div className="bar-fill" style={{ width: `${progressPercent}%` }} />
          </div>

          <ul className="queue-list">
            {queue.map((item) => (
              <li key={item.id} className={`queue-item ${item.status}`}>
                <div className="queue-item-main">
                  <span className="queue-name">{item.file.name}</span>
                  <span className="muted small">
                    {formatSize(item.file.size)}
                    {item.status === "pending" && " · Queued"}
                    {item.status === "uploading" && " · Analysing..."}
                    {item.status === "done" && ` · Added${item.song ? ` (${subtitle(item.song)})` : ""}`}
                    {item.status === "error" && ` · ${item.error}`}
                  </span>
                </div>
                <div className="queue-item-actions">
                  {item.status === "done" && item.song && (
                    <>
                      <button
                        type="button"
                        className="queue-action"
                        onClick={() =>
                          player.playFromList(
                            doneSongs,
                            doneSongs.findIndex((s) => s.song_id === item.song.song_id)
                          )
                        }
                      >
                        Play
                      </button>
                      <Link className="queue-action" to={`/songs/${item.song.song_id}`}>
                        Details
                      </Link>
                    </>
                  )}
                  {!busy && item.status !== "done" && (
                    <button
                      type="button"
                      className="queue-action"
                      onClick={() => removeItem(item.id)}
                      aria-label={`Remove ${item.file.name}`}
                    >
                      Remove
                    </button>
                  )}
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      {doneSongs.length === 1 && !busy && totalCount === 1 && <SongCard song={doneSongs[0]} />}
    </div>
  );
}
