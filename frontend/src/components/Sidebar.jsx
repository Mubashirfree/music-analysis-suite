import { NavLink } from "react-router-dom";
import Icon from "./Icons";

const LINKS = [
  { to: "/", label: "Home", icon: "home", end: true },
  { to: "/genres", label: "Genres", icon: "genre" },
  { to: "/moods", label: "Moods", icon: "mood" },
  { to: "/upload", label: "Upload", icon: "upload" },
];

// Left menu on a computer, bottom menu on a phone (the CSS decides).
export default function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="brand">
        <Icon name="note" size={28} className="brand-icon" />
        <span>Music Analysis Suite</span>
      </div>
      <nav aria-label="Main">
        {LINKS.map((link) => (
          <NavLink
            key={link.to}
            to={link.to}
            end={link.end}
            className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
          >
            <Icon name={link.icon} />
            <span>{link.label}</span>
          </NavLink>
        ))}
      </nav>
      <p className="sidebar-note">Genre and mood detection, similar-song search and auto-tagging.</p>
    </aside>
  );
}