// Browser-side checks for the local audio API.
export const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;

/**
 * @typedef {object} Prediction
 * @property {string} filename
 * @property {number} sizeBytes
 * @property {boolean} manipulated
 * @property {number} score Spoof score on the 0-100 scale used by the app.
 */

/**
 * Check the fields that the player and CSV export rely on.
 * @param {unknown} value
 * @returns {value is Prediction}
 */
export function isPrediction(value) {
  return (
    value !== null &&
    typeof value === "object" &&
    "filename" in value &&
    typeof value.filename === "string" &&
    "sizeBytes" in value &&
    typeof value.sizeBytes === "number" &&
    Number.isSafeInteger(value.sizeBytes) &&
    value.sizeBytes >= 0 &&
    "manipulated" in value &&
    typeof value.manipulated === "boolean" &&
    "score" in value &&
    typeof value.score === "number" &&
    value.score >= 0 &&
    value.score <= 100
  );
}
