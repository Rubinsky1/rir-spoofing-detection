import TopBar from "./components/TopBar/TopBar.jsx";
import SessionBar from "./components/SessionBar/SessionBar.jsx";
import Sidebar from "./components/Sidebar/Sidebar.jsx";
import Workspace from "./components/Workspace/Workspace.jsx";
import { useSessions } from "./hooks/useSessions.js";
import styles from "./App.module.css";

/** Compose the session workspace, recorder and results panel. */
export default function App() {
  const {
    sessions,
    activeSession,
    setActiveId,
    addSession,
    removeSession,
    addFiles,
    removeItem,
    analyseAll,
  } = useSessions();

  const { id, items } = activeSession;

  return (
    <div className={styles.app}>
      <TopBar />
      <div className={styles.body}>
        <SessionBar
          sessions={sessions}
          activeId={id}
          onSelect={setActiveId}
          onAdd={addSession}
          onRemove={removeSession}
        />
        {/* A new key releases the previous session's players and microphone. */}
        <Workspace
          key={id}
          items={items}
          onFiles={(files) => addFiles(id, files)}
          onRemove={(itemId) => removeItem(id, itemId)}
          onAnalyse={() => analyseAll(activeSession)}
        />
        <Sidebar items={items} />
      </div>
    </div>
  );
}
