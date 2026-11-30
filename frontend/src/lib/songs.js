import { listSongs } from "../api";
import { GENRE_LABELS } from "./palette";

// The API returns at most 200 songs per request, so keep asking until a page is not full.
export async function fetchAllSongs() {
  const limit = 200;
  const all = [];
  for (let offset = 0; ; offset += limit) {
    const page = await listSongs({ limit, offset });
    all.push(...page);
    if (page.length < limit) break;
  }
  return all;
}

export const genreOf = (song) => song.genre?.genre ?? null;
export const moodOf = (song) => song.mood?.quadrant ?? null;

// "mickeyscat-run-phonk-energy-no-copyright-637997.mp3" -> "Mickeyscat Run Phonk Energy No Copyright"
export function prettyTitle(filename = "") {
  const words = filename.replace(/\.[^.]+$/, "").split(/[-_.\s]+/).filter(Boolean);
  if (words.length >= 3 && /^\d{5,7}$/.test(words[words.length - 1])) words.pop();
  return words.map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ") || filename;
}

export function formatTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

// "Rock · Calm/Relaxed"
export function subtitle(song) {
  const genre = genreOf(song);
  const parts = [genre ? GENRE_LABELS[genre] ?? genre : null, moodOf(song)].filter(Boolean);
  return parts.join(" · ") || "Not analysed";
}