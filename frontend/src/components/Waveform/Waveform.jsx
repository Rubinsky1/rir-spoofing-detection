import { useEffect, useRef } from "react";
import { WAVEFORM_BUCKETS } from "../../audio/waveform.js";
import styles from "./Waveform.module.css";

const WIDTH = WAVEFORM_BUCKETS;
const HEIGHT = 160;

/** Draw the waveform and seek when the user clicks a position. */
export default function Waveform({ peaks, progress, onSeek }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const context = canvasRef.current.getContext("2d");
    context.clearRect(0, 0, WIDTH, HEIGHT);
    if (!peaks) return;

    const played = Math.floor(progress * WIDTH);
    for (let x = 0; x < peaks.length; x++) {
      const height = Math.max(1, peaks[x] * HEIGHT);
      context.fillStyle = x < played ? "#2f6fed" : "#9aa7c2";
      context.fillRect(x, (HEIGHT - height) / 2, 1, height);
    }
  }, [peaks, progress]);

  const handleClick = (event) => {
    const rect = event.currentTarget.getBoundingClientRect();
    onSeek((event.clientX - rect.left) / rect.width);
  };

  return (
    <canvas
      ref={canvasRef}
      className={styles.canvas}
      width={WIDTH}
      height={HEIGHT}
      onClick={handleClick}
    />
  );
}
