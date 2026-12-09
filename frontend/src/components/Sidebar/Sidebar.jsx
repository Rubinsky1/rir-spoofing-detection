import ResultCard from "../ResultCard/ResultCard.jsx";
import styles from "./Sidebar.module.css";

function csvCell(value) {
  return `"${String(value).replace(/"/g, '""')}"`;
}

function exportResults(items) {
  const rows = [["Bestandsnaam", "Voorspelling", "Score spoofing (%)"]];
  for (const item of items) {
    const name = /^[\s\uFEFF]*[=+\-@]/.test(item.file.name)
      ? `'${item.file.name}`
      : item.file.name;
    rows.push([
      name,
      item.result.manipulated ? "Spoofed" : "Real",
      String(item.result.score).replace(".", ","),
    ]);
  }
  const csv = `\uFEFF${rows.map((row) => row.map(csvCell).join(";")).join("\r\n")}\r\n`;
  const url = URL.createObjectURL(
    new Blob([csv], { type: "text/csv;charset=utf-8" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = "analyseresultaten.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Toont alleen de resultaten van de bestanden van de actieve sessie.
export default function Sidebar({ items }) {
  const withResults = items.filter((i) => i.result);

  return (
    <aside className={styles.sidebar}>
      <h2 className={styles.title}>Resultaten</h2>
      <button
        type="button"
        className={styles.export}
        disabled={withResults.length === 0}
        onClick={() => exportResults(withResults)}
      >
        Exporteer resultaten als CSV
      </button>
      {withResults.length === 0 ? (
        <p className={styles.empty}>Nog geen resultaten.</p>
      ) : (
        <div className={styles.list}>
          {withResults.map((i) => (
            <ResultCard key={i.id} name={i.file.name} result={i.result} />
          ))}
        </div>
      )}
    </aside>
  );
}
