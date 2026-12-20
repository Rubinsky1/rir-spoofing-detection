import { useEffect, useState } from "react";
import SessionBar from "./components/SessionBar/SessionBar.jsx";
import Sidebar from "./components/Sidebar/Sidebar.jsx";
import Workspace from "./components/Workspace/Workspace.jsx";
import { useSessions } from "./hooks/useSessions.js";
import { loadDetectorInfo } from "./api/audio.js";
import styles from "./App.module.css";

/** Each session owns its recordings. The detector is shared across sessions. */
export default function App() {
  const {
    sessions,
    activeSession,
    selectSession,
    addSession,
    removeSession,
    addFiles,
    removeItem,
    analyseAll,
  } = useSessions();
  const [detector, setDetector] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    loadDetectorInfo()
      .then(setDetector)
      .catch(() => {
        setError("Cannot reach the detector. Check the server and reload.");
      });
  }, []);

  return (
    <div className={styles.app}>
      <header className={styles.topbar}>
        <h1 className={styles.title}>RIR Spoofing Detection</h1>
        {detector && <span>Checkpoint · {detector.checkpoint}</span>}
        {error && <span role="alert">{error}</span>}
      </header>
      <div className={styles.body}>
        <SessionBar
          sessions={sessions}
          activeId={activeSession.id}
          onSelect={selectSession}
          onAdd={addSession}
          onRemove={removeSession}
        />
        {/* A new key releases the previous session's players and microphone. */}
        <Workspace
          key={activeSession.id}
          items={activeSession.items}
          extraRir={detector?.extraRir}
          onFiles={addFiles}
          onRemove={removeItem}
          onAnalyse={analyseAll}
        />
        <Sidebar items={activeSession.items} detector={detector} />
      </div>
    </div>
  );
}
