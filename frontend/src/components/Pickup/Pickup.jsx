import { useRef, useState } from "react";
import styles from "./Pickup.module.css";

/** Select or drop audio files; use a compact button in a populated session. */
export default function Pickup({ onFiles, compact = false }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (fileList) => {
    const files = Array.from(fileList ?? []).filter(
      (file) => file.type.startsWith("audio/") || /\.wav$/i.test(file.name),
    );

    if (files.length) onFiles(files);
  };

  const input = (
    <input
      ref={inputRef}
      type="file"
      accept="audio/*,.wav"
      multiple
      hidden
      onChange={(event) => {
        handleFiles(event.target.files);
        // Clear the input so the same file can be selected again.
        event.target.value = "";
      }}
    />
  );

  if (compact) {
    return (
      <>
        <button
          className={styles.compact}
          onClick={() => inputRef.current.click()}
        >
          Add files
        </button>
        {input}
      </>
    );
  }

  return (
    <div
      className={`${styles.pickup} ${dragging ? styles.dragging : ""}`}
      onClick={() => inputRef.current.click()}
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        handleFiles(event.dataTransfer.files);
      }}
    >
      <div className={styles.icon}>🎵</div>
      <p className={styles.text}>Drag one or more audio files here</p>
      <span className={styles.button}>Upload audio</span>
      {input}
    </div>
  );
}
