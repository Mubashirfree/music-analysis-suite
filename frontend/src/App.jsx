import { useEffect } from "react";
import { Link, Route, Routes, useLocation } from "react-router-dom";
import { PlayerProvider } from "./player/PlayerContext";
import NowPlaying from "./components/NowPlaying";
import PlayerBar from "./components/PlayerBar";
import Sidebar from "./components/Sidebar";
import BrowsePage from "./pages/BrowsePage";
import HomePage from "./pages/HomePage";
import SongPage from "./pages/SongPage";
import UploadPage from "./pages/UploadPage";

// Every new page starts at the top, like a real website.
function ScrollToTop() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname]);
  return null;
}

function NotFound() {
  return (
    <div className="page">
      <h1 className="page-title">Page not found</h1>
      <Link className="btn primary" to="/">
        Go to the home page
      </Link>
    </div>
  );
}

export default function App() {
  return (
    <PlayerProvider>
      <ScrollToTop />
      <Sidebar />
      <main className="main">
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/genres" element={<BrowsePage key="genre" kind="genre" />} />
          <Route path="/moods" element={<BrowsePage key="mood" kind="mood" />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/songs/:id" element={<SongPage />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>
      <PlayerBar />
      <NowPlaying />
    </PlayerProvider>
  );
}