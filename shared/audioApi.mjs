// These values are used in both Node and the browser. Keep local paths out of here.
export const DEFAULT_API_PORT = 3001;
export const ANALYSE_PATH = "/api/analyse";
export const RIR_PATH = "/api/manipulate-rir";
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
    Number.isSafeInteger(value.sizeBytes) &&
    "manipulated" in value &&
    typeof value.manipulated === "boolean" &&
    "score" in value &&
    typeof value.score === "number" &&
    value.score >= 0 &&
    value.score <= 100
  );
}
