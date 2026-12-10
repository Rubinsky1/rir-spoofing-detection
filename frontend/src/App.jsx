import TopBar from "./components/TopBar/TopBar.jsx";
import SessionBar from "./components/SessionBar/SessionBar.jsx";
import Sidebar from "./components/Sidebar/Sidebar.jsx";
import Pickup from "./components/Pickup/Pickup.jsx";
import Player from "./components/Player/Player.jsx";
import AnalyseButton from "./components/AnalyseButton/AnalyseButton.jsx";
import Recorder from "./components/Recorder/Recorder.jsx";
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

  const { items } = activeSession;
  const analysing = items.some((item) => item.status === "analysing");

  return (
    <div className={styles.app}>
      <TopBar />
      <div className={styles.body}>
        <SessionBar
          sessions={sessions}
          activeId={activeSession.id}
          onSelect={setActiveId}
          onAdd={addSession}
          onRemove={removeSession}
        />
        <main className={items.length ? styles.mainFilled : styles.main}>
          <div
            className={items.length ? styles.workspace : styles.emptyWorkspace}
          >
            <div className={styles.actions}>
              {items.length > 0 && (
                <>
                  <AnalyseButton
                    analysing={analysing}
                    count={items.length}
                    onClick={() => analyseAll(activeSession)}
                  />
                  <Pickup
                    compact
                    onFiles={(files) => addFiles(activeSession.id, files)}
                  />
                </>
              )}
              <Recorder
                key={activeSession.id}
                onFile={(file) => addFiles(activeSession.id, [file])}
              />
            </div>
            {items.length ? (
              items.map((item) => (
                <Player
                  key={item.id}
                  file={item.file}
                  status={item.status}
                  error={item.error}
                  onRemove={() => removeItem(activeSession.id, item.id)}
                />
              ))
            ) : (
              <Pickup onFiles={(files) => addFiles(activeSession.id, files)} />
            )}
          </div>
        </main>
        <Sidebar items={items} />
      </div>
    </div>
  );
}
