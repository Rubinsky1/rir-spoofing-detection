import { useEffect, useRef, useState } from "react";
import AudioProgress from "../AudioProgress/AudioProgress.jsx";
import Waveform from "../Waveform/Waveform.jsx";
import { useWaveform } from "../../hooks/useWaveform.js";
import styles from "./Player.module.css";

const STATUS_LABEL = {
  queued: "Queued",
  done: "Analysed",
  error: "Error",
};

/** Play a recording and display its waveform and analysis status. */
export default function Player({ file, status, upload, error, onRemove }) {
  const audioRef = useRef(null);
  const [time, setTime] = useState(0);
  const { peaks, duration, error: waveError } = useWaveform(file);

  // Object URLs must be released when the file changes or the player closes.
  useEffect(() => {
    const audio = audioRef.current;
    const url = URL.createObjectURL(file);
    audio.src = url;
    setTime(0);

    return () => {
      audio.pause();
      URL.revokeObjectURL(url);
    };
  }, [file]);

  /** Convert the clicked fraction of the waveform to seconds. */
  function seek(progress) {
    if (audioRef.current && duration) {
      audioRef.current.currentTime = progress * duration;
    }
  }

  return (
    <div className={styles.player}>
      <div className={styles.header}>
        <span className={styles.name}>{file.name}</span>
        {status === "analysing" && (
          <AudioProgress upload={upload} message="Analysing…" />
        )}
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
        onSeek={seek}
      />
      {(error || waveError) && (
        <p className={styles.error}>{error || waveError}</p>
      )}
      <audio
        ref={audioRef}
        className={styles.audio}
        controls
        onTimeUpdate={(event) => setTime(event.currentTarget.currentTime)}
      />
    </div>
  );
}
