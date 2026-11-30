import { Link } from "react-router-dom";
import CoverArt from "./CoverArt";
import Icon from "./Icons";
import { colorsFor } from "../lib/palette";
import { prettyTitle, subtitle } from "../lib/songs";

// One song in a grid. The cover plays it, the title opens its analysis page.
export default function SongTile({ song, by = "genre", active = false, playing = false, onPlay }) {
  const title = prettyTitle(song.filename);
  const showPause = active && playing;
  return (
    <article className={active ? "tile active" : "tile"}>
      <button className="tile-cover" onClick={onPlay} aria-label={`${showPause ? "Pause" : "Play"} ${title}`}>
        <CoverArt colors={colorsFor(song, by)} seed={song.song_id} />
        <span className="tile-play">
          <Icon name={showPause ? "pause" : "play"} size={24} />
        </span>
      </button>
      <Link to={`/songs/${song.song_id}`} className="tile-title" title={title}>
        {title}
      </Link>
      <p className="tile-sub">{subtitle(song)}</p>
    </article>
  );
}