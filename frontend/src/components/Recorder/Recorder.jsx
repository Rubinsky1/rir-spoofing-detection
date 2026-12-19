import { useRecorder } from "../../hooks/useRecorder.js";
import styles from "./Recorder.module.css";

/** Offer normal recording and the optional extra room response. */
export default function Recorder({ onFile }) {
  const { status, error, start, stop } = useRecorder(onFile);

  return (
    <div className={styles.recorder}>
      {status === "recording" ? (
        <button type="button" className={styles.stop} onClick={stop}>
          Stop recording
        </button>
      ) : (
        <>
          <button
            type="button"
            className={styles.record}
            onClick={() => start(false)}
            disabled={status !== "idle"}
          >
            Start recording (normal)
          </button>
          <button
            type="button"
            className={styles.record}
            onClick={() => start(true)}
            disabled={status !== "idle"}
          >
            Start recording (extra RIR)
          </button>
        </>
      )}
      <span className={styles.status} role="status">
        {status === "recording" ? "Recording in progress" : ""}
      </span>
      {status === "requesting" && (
        <span role="status">Opening microphone...</span>
      )}
      {status === "processing" && (
        <span role="status">Processing recording...</span>
      )}
      <span className={styles.help}>
        An extra RIR adds reverberation to the existing recording.
      </span>
      {error && (
        <span className={styles.error} role="alert">
          {error}
        </span>
      )}
    </div>
  );
}
