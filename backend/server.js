import http from "node:http";
import {
  ANALYSE_PATH,
  RIR_PATH,
  MAX_UPLOAD_BYTES,
} from "../shared/audioApi.mjs";
import { analyse, manipulateRir } from "./src/audio.js";
import { PORT } from "./src/config.js";

/** Send a JSON response with the given HTTP status. */
function sendJson(res, status, body) {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

/** Decode the filename supplied by the frontend, falling back if malformed. */
function uploadFilename(req) {
  const filename = req.headers["x-filename"] || "unknown";
  try {
    return decodeURIComponent(filename);
  } catch {
    return "unknown";
  }
}

/** Log internal details but return a short, user-facing error. */
function sendUploadError(res, error, manipulate) {
  if (manipulate) {
    console.error("RIR manipulation failed:", error.message);
    return sendJson(res, 500, {
      error: "RIR manipulation failed. Check VOICES_DIR and the recording.",
    });
  }

  console.error("Analysis failed:", error.message);
  // The prediction CLI uses exit codes 2 and 3 for input and checkpoint errors.
  const status = error.code === 2 ? 400 : error.code === 3 ? 503 : 500;
  const messages = {
    400: "Invalid or unreadable audio file.",
    503: "Detection model unavailable. Check the model file.",
  };
  sendJson(res, status, { error: messages[status] || "Analysis failed." });
}

/** Process the collected upload and respond with JSON or WAV audio. */
async function respondToUpload(req, res, buffer, manipulate) {
  try {
    if (manipulate) {
      const wav = await manipulateRir(buffer);
      res.writeHead(200, { "Content-Type": "audio/wav" });
      res.end(wav);
    } else {
      sendJson(res, 200, await analyse(buffer, uploadFilename(req)));
    }
  } catch (error) {
    sendUploadError(res, error, manipulate);
  }
}

/** Collect a raw audio upload, enforcing the size limit before processing. */
function handleUpload(req, res, manipulate = false) {
  const chunks = [];
  let size = 0;
  let aborted = false;

  req.on("data", (chunk) => {
    if (aborted) return;

    size += chunk.length;
    if (size > MAX_UPLOAD_BYTES) {
      aborted = true;
      res.setHeader("Connection", "close");
      return sendJson(res, 413, { error: "File too large" });
    }

    chunks.push(chunk);
  });

  req.on("end", async () => {
    if (aborted) return;
    if (size === 0) return sendJson(res, 400, { error: "No file received" });

    await respondToUpload(req, res, Buffer.concat(chunks), manipulate);
  });
}

/** Route supported POST requests to the upload handler. */
function handleRequest(req, res) {
  if (req.method === "POST" && req.url === ANALYSE_PATH)
    return handleUpload(req, res);
  if (req.method === "POST" && req.url === RIR_PATH)
    return handleUpload(req, res, true);

  sendJson(res, 404, { error: "Not found" });
}

http.createServer(handleRequest).listen(PORT, () => {
  console.log(`Backend running on http://localhost:${PORT}`);
});
