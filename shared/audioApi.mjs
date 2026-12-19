// These values are used in both Node and the browser. Keep local paths out of here.
const DEFAULT_API_PORT = 3001;
export const ANALYSE_PATH = "/api/analyse";
export const RIR_PATH = "/api/manipulate-rir";
export const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;

/**
 * Node can interpret a nonnumeric string as a socket path. Vite needs a TCP port.
 * @param {string | undefined} value PORT from the shell or the root .env file.
 */
export function apiPort(value) {
  if (!value) return DEFAULT_API_PORT;

  const port = Number(value);
  if (!/^\d+$/.test(value) || port < 1 || port > 65535) {
    throw new Error("PORT must be a number between 1 and 65535.");
  }
  return port;
}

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
