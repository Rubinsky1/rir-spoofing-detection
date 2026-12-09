import ResultCard from "../ResultCard/ResultCard.jsx";
import styles from "./Sidebar.module.css";

/** Quote CSV cells and escape embedded quotation marks. */
function csvCell(value) {
  return `"${String(value).replace(/"/g, '""')}"`;
}

/** Download the current results as an Excel-friendly CSV file. */
function exportResults(items) {
  const rows = [["Filename", "Prediction", "Spoofing score (%)"]];

  for (const item of items) {
    // Prevent filenames beginning with formula characters from being evaluated.
    const name = /^[\s\uFEFF]*[=+\-@]/.test(item.file.name)
      ? `'${item.file.name}`
      : item.file.name;
    rows.push([
      name,
      item.result.manipulated ? "Spoofed" : "Real",
      String(item.result.score).replace(".", ","),
    ]);
  }

  // Use semicolons, decimal commas and a UTF-8 BOM for Dutch Excel.
  const csv = `\uFEFF${rows.map((row) => row.map(csvCell).join(";")).join("\r\n")}\r\n`;
  const url = URL.createObjectURL(
    new Blob([csv], { type: "text/csv;charset=utf-8" }),
  );
  const link = document.createElement("a");

  link.href = url;
  link.download = "analysis-results.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();

  // Give the browser time to start the download before revoking the URL.
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Show and export results from the active session. */
export default function Sidebar({ items }) {
  const withResults = items.filter((item) => item.result);

  return (
    <aside className={styles.sidebar}>
      <h2 className={styles.title}>Results</h2>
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
