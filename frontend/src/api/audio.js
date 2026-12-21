import { MAX_UPLOAD_BYTES, isPrediction } from "./contract.js";

/**
 * @callback UploadProgress
 * @param {number | undefined} fraction Undefined while waiting for the server.
 */

/** A proxy may return text instead of the API's JSON error. */
async function readJson(blob) {
  try {
    return JSON.parse(await blob.text());
  } catch {
    return null;
  }
}

/**
 * Send the raw audio so the upload counter and the file use the same units.
 * @param {string} path
 * @param {Blob} audio
 * @param {UploadProgress} [onUpload]
 * @param {string} [filename]
 * @returns {Promise<Blob>}
 */
async function upload(path, audio, onUpload, filename) {
  if (!audio.size) throw new Error("The audio file is empty.");
  if (audio.size > MAX_UPLOAD_BYTES)
    throw new Error("The audio exceeds 100 MiB.");

  // XMLHttpRequest exposes upload progress separately from the response.
  const request = new XMLHttpRequest();
  request.open("POST", path);
  request.responseType = "blob";
  if (filename)
    request.setRequestHeader("X-Filename", encodeURIComponent(filename));

  await new Promise((resolve, reject) => {
    request.upload.onprogress = ({ loaded }) => {
      if (loaded < audio.size) onUpload?.(loaded / audio.size);
    };
    request.upload.onload = () => onUpload?.(undefined);
    request.onload = () => resolve();
    request.onerror = () => reject(new Error("Cannot reach the detector."));
    request.onabort = () => reject(new Error("Audio request cancelled."));
    onUpload?.(0);
    request.send(audio);
  });

  if (request.status < 200 || request.status >= 300) {
    const body = await readJson(request.response);
    throw new Error(
      body?.error || `Audio request failed (HTTP ${request.status})`,
    );
  }
  return request.response;
}

/**
 * Score an uploaded or recorded file.
 * @param {File} file
 * @param {UploadProgress} [onUpload]
 * @returns {Promise<import("./contract.js").Prediction>}
 */
export async function analyseFile(file, onUpload) {
  const blob = await upload("/api/analyse", file, onUpload, file.name);
  const prediction = await readJson(blob);
  if (!isPrediction(prediction)) throw new Error("Invalid analysis result.");
  return prediction;
}

/**
 * Ask the server for a WAV containing the additional room response.
 * @param {Blob} wav
 * @param {UploadProgress} [onUpload]
 */
export async function applyExtraRir(wav, onUpload) {
  const result = await upload("/api/manipulate-rir", wav, onUpload);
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
