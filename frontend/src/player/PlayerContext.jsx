import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { audioUrl, similarTo } from "../api";

// One audio element and one queue for the whole app, so the music keeps playing
// while the person moves between pages.
const PlayerContext = createContext(null);

export function usePlayer() {
  return useContext(PlayerContext);
}

function readAutoplay() {
  try {
    return localStorage.getItem("autoplay") === "1";
  } catch {
    return false;
  }
}

export function PlayerProvider({ children }) {
  const audioRef = useRef(null);
  const played = useRef(new Set()); // songs already heard since the person last chose one
  const endedRef = useRef(() => {});

  const [queue, setQueue] = useState([]);
  const [index, setIndex] = useState(-1);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolume] = useState(0.8);
  const [autoplay, setAutoplayState] = useState(readAutoplay);
  const [expanded, setExpanded] = useState(false);
  const [recState, setRecState] = useState({ id: null, items: [], library: 0, loading: false });

  const current = index >= 0 ? queue[index] : null;
  const currentId = current ? current.song_id : null;

  // Recommendations only count if they belong to the song that is playing now.
  const recs = recState.id === currentId ? recState.items : [];
  const upNext = autoplay
    ? recs.find((s) => !played.current.has(s.song_id)) || recs[0] || null
    : queue[index + 1] || null;

  // Load and start the audio whenever the current song changes.
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio || currentId === null) return;
    audio.src = audioUrl(currentId);
    audio.play().catch(() => setPlaying(false));
    played.current.add(currentId);
  }, [currentId]);

  // Ask the similarity search for songs like the current one.
  useEffect(() => {
    if (currentId === null) return;
    let cancelled = false;
    setRecState({ id: currentId, items: [], library: 0, loading: true });
    similarTo(currentId, 30)
      .then((hits) => {
        if (cancelled) return;
        const playable = hits.filter((h) => h.source === "catalogue" && h.song);
        setRecState({
          id: currentId,
          items: playable.map((h) => ({ ...h.song, score: h.score })),
          library: hits.length - playable.length,
          loading: false,
        });
      })
      .catch(() => {
        if (!cancelled) setRecState({ id: currentId, items: [], library: 0, loading: false });
      });
    return () => {
      cancelled = true;
    };
  }, [currentId]);

  // Connect the audio element's events to React state (once).
  useEffect(() => {
    const audio = audioRef.current;
    const finite = (v) => (Number.isFinite(v) ? v : 0);
    const handlers = {
      timeupdate: () => setTime(audio.currentTime),
      loadedmetadata: () => setDuration(finite(audio.duration)),
      durationchange: () => setDuration(finite(audio.duration)),
      play: () => setPlaying(true),
      pause: () => setPlaying(false),
      ended: () => endedRef.current(),
    };
    Object.entries(handlers).forEach(([name, fn]) => audio.addEventListener(name, fn));
    return () => Object.entries(handlers).forEach(([name, fn]) => audio.removeEventListener(name, fn));
  }, []);

  useEffect(() => {
    if (audioRef.current) audioRef.current.volume = volume;
  }, [volume]);

  const togglePlay = useCallback(() => {
    const audio = audioRef.current;
    if (!audio || currentId === null) return;
    if (audio.paused) audio.play().catch(() => {});
    else audio.pause();
  }, [currentId]);

  // Play a song from a list. The rest of the list becomes the queue.
  const playFromList = useCallback(
    (list, start = 0) => {
      if (!list.length) return;
      if (list[start].song_id === currentId) {
        setQueue(list);
        setIndex(start);
        togglePlay();
        return;
      }
      played.current = new Set();
      setQueue(list);
      setIndex(start);
    },
    [currentId, togglePlay],
  );

  // Go to the next song: the most similar unplayed one if "similar" is on, else the next in the queue.
  const next = useCallback(() => {
    if (!upNext) return false;
    if (autoplay) setQueue([...queue.slice(0, index + 1), upNext]);
    setIndex(index + 1);
    return true;
  }, [upNext, autoplay, queue, index]);

  useEffect(() => {
    endedRef.current = () => {
      if (!next()) setPlaying(false);
    };
  }, [next]);

  const prev = useCallback(() => {
    const audio = audioRef.current;
    if (audio && audio.currentTime > 3) {
      audio.currentTime = 0;
    } else if (index > 0) {
      setIndex(index - 1);
    } else if (audio) {
      audio.currentTime = 0;
    }
  }, [index]);

  const seek = useCallback((seconds) => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.currentTime = seconds;
    setTime(seconds);
  }, []);

  const setAutoplay = useCallback((on) => {
    setAutoplayState(on);
    try {
      localStorage.setItem("autoplay", on ? "1" : "0");
    } catch {
      /* storage is not available, the choice just won't be remembered */
    }
  }, []);

  // The space bar plays and pauses, unless the person is typing or pressing a button.
  useEffect(() => {
    function onKey(event) {
      const blocked = ["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A"];
      if (event.code !== "Space" || blocked.includes(event.target.tagName)) return;
      event.preventDefault();
      togglePlay();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay]);

  const value = {
    current, playing, time, duration, volume, autoplay, expanded, upNext,
    recs, recsLoading: recState.loading && recState.id === currentId, libraryCount: recState.library,
    playFromList, togglePlay, next, prev, seek, setVolume, setAutoplay, setExpanded,
  };

  return (
    <PlayerContext.Provider value={value}>
      {children}
      <audio ref={audioRef} preload="auto" />
    </PlayerContext.Provider>
  );
}