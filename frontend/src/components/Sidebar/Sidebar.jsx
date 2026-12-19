import { exportResults } from "../../sessions/exportResults.js";
import ResultCard from "../ResultCard/ResultCard.jsx";
import styles from "./Sidebar.module.css";

/** Show and export results from the active session. */
export default function Sidebar({ items }) {
  const withResults = items.filter((item) => item.result);

  return (
    <aside className={styles.sidebar}>
      <h2 className={styles.title}>Results</h2>
      <p className={styles.note}>
        The detector scores only the first four seconds of each file, even if
        you start playback later.
      </p>
      <button
        type="button"
        className={styles.export}
        disabled={withResults.length === 0}
        onClick={() => exportResults(withResults)}
      >
        Export results as CSV
      </button>
      {withResults.length === 0 ? (
        <p className={styles.empty}>No results yet.</p>
      ) : (
        <div className={styles.list}>
          {withResults.map((item) => (
            <ResultCard
              key={item.id}
              name={item.file.name}
              result={item.result}
            />
          ))}
        </div>
      )}
    </aside>
  );
}
