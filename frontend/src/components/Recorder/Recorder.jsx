import { useRecorder } from "../../hooks/useRecorder.js";
import AudioProgress from "../AudioProgress/AudioProgress.jsx";
import styles from "./Recorder.module.css";

/** Offer normal recording and the optional extra room response. */
export default function Recorder({ onFile, extraRir }) {
  const { status, upload, error, start, stop } = useRecorder(onFile);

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
            disabled={!extraRir || status !== "idle"}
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
        <span role="status">
          <AudioProgress upload={upload} message="Processing recording…" />
        </span>
      )}
      <span className={styles.help}>
        {extraRir === false ? (
          <>
            To enable extra reverb, run{" "}
            <code>uv run --no-sync rir.py fetch-rir</code> and reload.
          </>
        ) : (
          "An extra RIR adds the response of room 1, microphone 1."
        )}
      </span>
      {error && (
        <span className={styles.error} role="alert">
          {error}
        </span>
      )}
    </div>
  );
}
