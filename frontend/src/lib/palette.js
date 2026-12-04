// Names and colours for the ten genres and the four moods.
// Covers, chips and banners all read their colours from here.
export const GENRES = [
  "blues", "classical", "country", "disco", "hiphop",
  "jazz", "metal", "pop", "reggae", "rock",
];
export const MOODS = ["Happy/Excited", "Angry/Tense", "Sad/Depressed", "Calm/Relaxed"];

export const GENRE_LABELS = {
  blues: "Blues", classical: "Classical", country: "Country", disco: "Disco",
  hiphop: "Hip-Hop", jazz: "Jazz", metal: "Metal", pop: "Pop", reggae: "Reggae", rock: "Rock",
};

export const GENRE_COLORS = {
  blues: ["#1e3a8a", "#38bdf8"],
  classical: ["#6d28d9", "#c4b5fd"],
  country: ["#b45309", "#fbbf24"],
  disco: ["#be185d", "#f472b6"],
  hiphop: ["#1f2937", "#f59e0b"],
  jazz: ["#7c2d12", "#fb923c"],
  metal: ["#27272a", "#a1a1aa"],
  pop: ["#db2777", "#fb7185"],
  reggae: ["#166534", "#facc15"],
  rock: ["#991b1b", "#f97316"],
};

export const MOOD_COLORS = {
  "Happy/Excited": ["#d97706", "#fde047"],
  "Angry/Tense": ["#991b1b", "#f87171"],
  "Sad/Depressed": ["#1e3a8a", "#818cf8"],
  "Calm/Relaxed": ["#0f766e", "#5eead4"],
};

export const DEFAULT_COLORS = ["#404040", "#737373"];

// Colours for one song. `by` says which label should win: "genre" or "mood".
export function colorsFor(song, by = "genre") {
  const genre = GENRE_COLORS[song?.genre?.genre];
  const mood = MOOD_COLORS[song?.mood?.quadrant];
  const order = by === "mood" ? [mood, genre] : [genre, mood];
  return order.find(Boolean) || DEFAULT_COLORS;
}