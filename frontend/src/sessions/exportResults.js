/** Quote CSV cells and escape embedded quotation marks. */
function csvCell(value) {
  return `"${String(value).replace(/"/g, '""')}"`;
}

/**
 * Format completed predictions for Dutch Excel.
 * @param {import("./state.js").Item[]} items
 */
export function resultsCsv(items) {
  const rows = [["Filename", "Prediction", "Spoofing score (%)"]];

  for (const item of items) {
    if (!item.result) continue;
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
  return `\uFEFF${rows.map((row) => row.map(csvCell).join(";")).join("\r\n")}\r\n`;
}

/** Download only the results from the selected session. */
export function exportResults(items) {
  const csv = resultsCsv(items);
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
