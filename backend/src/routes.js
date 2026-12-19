import { ANALYSE_PATH, RIR_PATH } from "../../shared/audioApi.mjs";
import { analyse, manipulateRir } from "./audio.js";
import { readUpload, sendJson, uploadFilename } from "./http.js";

/** Only prediction errors use the exit codes defined by analysis/cli.py. */
function sendPredictionError(res, error) {
  switch (error.code) {
    case 2:
      return sendJson(res, 400, { error: "Invalid or unreadable audio file." });
    case 3:
      return sendJson(res, 503, {
        error: "Detection model unavailable. Check the model file.",
      });
    default:
      return sendJson(res, 500, { error: "Analysis failed." });
  }
}

/**
 * Both routes accept raw audio. Prediction returns JSON and extra reverb returns a WAV.
 * @param {import("node:http").IncomingMessage} req
 * @param {import("node:http").ServerResponse} res
 */
export async function handleRequest(req, res) {
  if (req.method !== "POST" || ![ANALYSE_PATH, RIR_PATH].includes(req.url)) {
    return sendJson(res, 404, { error: "Not found" });
  }

  try {
    const buffer = await readUpload(req, res);
    if (!buffer || res.destroyed) return;

    if (req.url === ANALYSE_PATH) {
      const result = await analyse(buffer, uploadFilename(req));
      return sendJson(res, 200, result);
    }

    const wav = await manipulateRir(buffer);
    if (res.destroyed) return;
    res.writeHead(200, { "Content-Type": "audio/wav" });
    res.end(wav);
  } catch (error) {
    if (res.destroyed) return;
    // Keep local paths and Python tracebacks out of the HTTP response.
    console.error(req.url, error.message);
    if (req.url === ANALYSE_PATH) return sendPredictionError(res, error);
    sendJson(res, 500, {
      error: "RIR manipulation failed. Check VOICES_DIR and the recording.",
    });
  }
}
