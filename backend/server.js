const http = require("node:http");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
const { execFile } = require("node:child_process");

const PORT = process.env.PORT || 3001;
const PYTHON =
  process.env.PYTHON || (process.platform === "win32" ? "python" : "python3");
const ROOT_DIR = path.resolve(__dirname, "..");
const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;
const PYTHON_TIMEOUT_MS = 120_000;

/** Send a JSON response with the given HTTP status. */
function sendJson(res, status, body) {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

/** Run a task in a unique temporary directory and always remove its files. */
async function withTemporaryDirectory(task) {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), "rir-"));

  try {
    return await task(directory);
  } finally {
    await fs.rm(directory, { recursive: true, force: true });
  }
}

/** Invoke a Python module from the repository root and return stdout. */
function runPython(moduleName, args, exitStatuses = {}) {
  return new Promise((resolve, reject) => {
    execFile(
      PYTHON,
      ["-m", moduleName, ...args],
      { cwd: ROOT_DIR, timeout: PYTHON_TIMEOUT_MS },
      (err, stdout, stderr) => {
        if (err) {
          const error = new Error(stderr.trim() || err.message);
          const status = exitStatuses[err.code];
          if (status) error.status = status;
          return reject(error);
        }

        resolve(stdout);
      },
    );
  });
}

/** Analyse an uploaded file and retain its original display name. */
async function analyse(buffer, filename) {
  const extension = path
    .extname(filename)
    .replace(/[^.\w]/g, "")
    .slice(0, 10);

  return withTemporaryDirectory(async (directory) => {
    const file = path.join(directory, `upload${extension}`);
    await fs.writeFile(file, buffer);

    // Python exit codes distinguish invalid input from an unavailable model.
    const stdout = await runPython("analysis.analyse", [file], {
      2: 400,
      3: 503,
    });
    const result = JSON.parse(stdout);
    if (result.error) throw new Error(result.error);

    return { ...result, filename };
  });
}

/** Apply an extra room response and return the resulting WAV bytes. */
async function manipulateRir(buffer) {
  return withTemporaryDirectory(async (directory) => {
    const input = path.join(directory, "input.wav");
    const output = path.join(directory, "output.wav");

    await fs.writeFile(input, buffer);
    await runPython("analysis.manipulate_rir", [input, output]);

    return fs.readFile(output);
  });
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
  const status = error.status || 500;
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

/** Collect a raw audio upload, enforing the size limit before processing. */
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
  if (req.method === "POST" && req.url === "/api/analyse")
    return handleUpload(req, res);
  if (req.method === "POST" && req.url === "/api/manipulate-rir")
    return handleUpload(req, res, true);

  sendJson(res, 404, { error: "Not found" });
}

http.createServer(handleRequest).listen(PORT, () => {
  console.log(`Backend running on http://localhost:${PORT}`);
});
