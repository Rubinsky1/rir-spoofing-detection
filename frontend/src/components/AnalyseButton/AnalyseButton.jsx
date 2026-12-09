import styles from "./AnalyseButton.module.css";

/** Start analysis for the current session. */
export default function AnalyseButton({ analysing, count, onClick }) {
  const label = count > 1 ? `Analyse (${count} files)` : "Analyse";

  return (
    <button className={styles.button} disabled={analysing} onClick={onClick}>
      {analysing ? "Analysing…" : label}
    </button>
  );
}
