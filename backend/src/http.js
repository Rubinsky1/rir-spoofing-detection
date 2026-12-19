import { MAX_UPLOAD_BYTES } from "../../shared/audioApi.mjs";

/** Send a JSON object unless the browser has already closed the connection. */
export function sendJson(res, status, body) {
  if (res.destroyed) return;
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

/** Read the original display name, allowing non-ASCII filenames. */
export function uploadFilename(req) {
  try {
    return decodeURIComponent(req.headers["x-filename"] || "unknown");
  } catch {
    return "unknown";
  }
}

/** Stop buffering the body and close the connection after the error response. */
function rejectLargeUpload(req, res) {
  res.setHeader("Connection", "close");
  sendJson(res, 413, { error: "File too large" });
  req.resume();
}

/**
 * Read a raw audio body, or send an error and return null.
 * @param {import("node:http").IncomingMessage} req
 * @param {import("node:http").ServerResponse} res
 * @returns {Promise<Buffer | null>}
 */
export async function readUpload(req, res) {
  if (Number(req.headers["content-length"]) > MAX_UPLOAD_BYTES) {
    rejectLargeUpload(req, res);
    return null;
  }

  const chunks = [];
  let size = 0;

  // Chunked uploads may have no Content-Length. Keep the socket open for a 413.
  for await (const chunk of req.iterator({ destroyOnReturn: false })) {
    size += chunk.length;
    if (size > MAX_UPLOAD_BYTES) {
      rejectLargeUpload(req, res);
      return null;
    }
    chunks.push(chunk);
  }

  if (size === 0) {
    sendJson(res, 400, { error: "No file received" });
    return null;
  }

  return Buffer.concat(chunks, size);
}
