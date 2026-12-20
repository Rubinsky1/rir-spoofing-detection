import { MAX_UPLOAD_BYTES, isPrediction } from "./contract.js";

/**
 * Send the audio bytes directly. The backend reads the filename separately.
 * @param {string} path
 * @param {Blob} audio
 * @param {string} [filename]
 */
async function upload(path, audio, filename) {
  if (!audio.size) throw new Error("The audio file is empty.");
  if (audio.size > MAX_UPLOAD_BYTES)
    throw new Error("The audio exceeds 100 MiB.");

  const response = await fetch(path, {
    method: "POST",
    headers: filename ? { "X-Filename": encodeURIComponent(filename) } : {},
    body: audio,
  });

  if (!response.ok) {
    // A proxy error can return plain text instead of the API's JSON error.
    const body = await response.json().catch(() => null);
    throw new Error(
      body?.error || `Audio request failed (HTTP ${response.status})`,
    );
  }
  return response;
}

/**
 * Score an uploaded or recorded file.
 * @param {File} file
 * @returns {Promise<import("./contract.js").Prediction>}
 */
export async function analyseFile(file) {
  const response = await upload("/api/analyse", file, file.name);
  const prediction = await response.json().catch(() => null);
  if (!isPrediction(prediction)) throw new Error("Invalid analysis result.");
  return prediction;
}

/**
 * Ask the server for a WAV containing the additional room response.
 * @param {Blob} wav
 */
export async function applyExtraRir(wav) {
  const response = await upload("/api/manipulate-rir", wav);
  const result = await response.blob();
  if (result.type !== "audio/wav" || !result.size) {
    throw new Error("The server did not return a WAV recording.");
  }
  if (result.size > MAX_UPLOAD_BYTES) {
    throw new Error("The manipulated recording exceeds 100 MiB.");
  }
  return result;
}

/** Ask the running detector which weights and recording options it has. */
export async function loadDetectorInfo() {
  const response = await fetch("/api/info", { cache: "no-store" });
  if (!response.ok) throw new Error("Cannot read detector settings");
  return response.json();
}
