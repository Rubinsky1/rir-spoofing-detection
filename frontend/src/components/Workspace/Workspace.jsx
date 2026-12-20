import { batchProgress } from "../../sessions/state.js";
import Pickup from "../Pickup/Pickup.jsx";
import Player from "../Player/Player.jsx";
import Recorder from "../Recorder/Recorder.jsx";
import styles from "./Workspace.module.css";

/**
 * Render one session's input controls and players.
 * @param {object} props
 * @param {import("../../sessions/state.js").Item[]} props.items
 * @param {boolean} [props.extraRir]
 * @param {(files: File[]) => void} props.onFiles
 * @param {(itemId: string) => void} props.onRemove
 * @param {() => void} props.onAnalyse
 */
export default function Workspace({
  items,
  extraRir,
  onFiles,
  onRemove,
  onAnalyse,
}) {
  const hasFiles = items.length > 0;
  const { total, finished, failed } = batchProgress(items);
  const analysing = finished < total;

  return (
    <main className={hasFiles ? styles.mainFilled : styles.main}>
      <div className={hasFiles ? styles.workspace : styles.emptyWorkspace}>
        <div className={styles.actions}>
          {hasFiles && (
            <>
              <button
                className={styles.analyse}
                disabled={analysing}
                onClick={onAnalyse}
              >
                {analysing
                  ? "Analysing…"
                  : items.length > 1
                    ? `Analyse (${items.length} files)`
                    : "Analyse"}
              </button>
              <Pickup compact onFiles={onFiles} />
            </>
          )}
          <Recorder extraRir={extraRir} onFile={(file) => onFiles([file])} />
        </div>

        {total > 1 && (analysing || total === items.length) && (
          <div className={styles.batch}>
            <span role="status">
              {finished} of {total} files processed
              {failed > 0 && ` · ${failed} failed`}
            </span>
            <progress
              aria-label="Files processed"
              max={total}
              value={finished}
            />
          </div>
        )}
        {!hasFiles && <Pickup onFiles={onFiles} />}
        {items.map((item) => (
          <Player
            key={item.id}
            file={item.file}
            status={item.status}
            upload={item.upload}
            error={item.error}
            onRemove={() => onRemove(item.id)}
          />
        ))}
      </div>
    </main>
  );
}
