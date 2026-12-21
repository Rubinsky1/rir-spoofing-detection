import styles from "./AudioProgress.module.css";

/**
 * Once the bytes have arrived, the server has no remaining-time estimate.
 * Leaving the value unset lets the browser show an indeterminate bar.
 * @param {{upload?: number, message: string}} props
 */
export default function AudioProgress({ upload, message }) {
  const sending = upload !== undefined;
  const label = sending ? "Uploading" : message;

  return (
    <span className={styles.progress}>
      <progress aria-label={label} value={upload} />
      {sending ? `Uploading ${Math.floor(upload * 100)}%` : message}
    </span>
  );
}
