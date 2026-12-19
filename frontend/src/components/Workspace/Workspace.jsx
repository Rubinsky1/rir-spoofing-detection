import AnalyseButton from "../AnalyseButton/AnalyseButton.jsx";
import Pickup from "../Pickup/Pickup.jsx";
import Player from "../Player/Player.jsx";
import Recorder from "../Recorder/Recorder.jsx";
import styles from "./Workspace.module.css";

/**
 * Render one session's input controls and players.
 * @param {object} props
 * @param {import("../../sessions/state.js").Item[]} props.items
 * @param {(files: File[]) => void} props.onFiles
 * @param {(itemId: string) => void} props.onRemove
 * @param {() => void} props.onAnalyse
 */
export default function Workspace({ items, onFiles, onRemove, onAnalyse }) {
  const hasFiles = items.length > 0;
  const analysing = items.some((item) => item.status === "analysing");

  return (
    <main className={hasFiles ? styles.mainFilled : styles.main}>
      <div className={hasFiles ? styles.workspace : styles.emptyWorkspace}>
        <div className={styles.actions}>
          {hasFiles && (
            <>
              <AnalyseButton
                analysing={analysing}
                count={items.length}
                onClick={onAnalyse}
              />
              <Pickup compact onFiles={onFiles} />
            </>
          )}
          <Recorder onFile={(file) => onFiles([file])} />
        </div>

        {!hasFiles && <Pickup onFiles={onFiles} />}
        {items.map((item) => (
          <Player
            key={item.id}
            file={item.file}
            status={item.status}
            error={item.error}
            onRemove={() => onRemove(item.id)}
          />
        ))}
      </div>
    </main>
  );
}
