import { useEffect, useState } from "react";
import Waveform from "../Waveform/Waveform.jsx";
import { useWaveform } from "../../hooks/useWaveform.js";
import styles from "./Player.module.css";

const STATUS_LABEL = {
  analysing: "Analysing…",
  done: "Analysed",
  error: "Error",
};

/** Play a recording and display its waveform and analysis status. */
export default function Player({ file, status, error, onRemove }) {
  const [url, setUrl] = useState(null);
  const [time, setTime] = useState(0);
  const [audio, setAudio] = useState(null);
  const { peaks, duration, error: waveError } = useWaveform(file);

  // Object URLs must be released when the file changes or the player closes.
  useEffect(() => {
    const objectUrl = URL.createObjectURL(file);
    setUrl(objectUrl);
    setTime(0);

    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  return (
    <div className={styles.player}>
      <div className={styles.header}>
        <span className={styles.name}>{file.name}</span>
        {STATUS_LABEL[status] && (
          <span className={`${styles.status} ${styles[status]}`}>
            {STATUS_LABEL[status]}
          </span>
        )}
        <button className={styles.remove} title="Remove" onClick={onRemove}>
          ×
        </button>
      </div>
      <Waveform
        peaks={peaks}
        progress={duration ? time / duration : 0}
        onSeek={(progress) =>
          audio && duration && (audio.currentTime = progress * duration)
        }
      />
      {(error || waveError) && (
        <p className={styles.error}>{error || waveError}</p>
      )}
      <audio
        ref={setAudio}
        className={styles.audio}
        src={url ?? undefined}
        controls
        onTimeUpdate={(event) => setTime(event.currentTarget.currentTime)}
      />
    </div>
  );
}
