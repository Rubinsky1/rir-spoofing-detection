const http = require('http');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFile } = require('child_process');

const PORT = process.env.PORT || 3001;
const venvPython = path.join(__dirname, '..', '.venv', process.platform === 'win32' ? 'Scripts' : 'bin', process.platform === 'win32' ? 'python.exe' : 'python');
const PYTHON = process.env.PYTHON || (fs.existsSync(venvPython) ? venvPython : (process.platform === 'win32' ? 'python' : 'python3'));
const SCRIPT = path.join(__dirname, '..', 'analysis', 'analyse.py');
const RIR_SCRIPT = path.join(__dirname, '..', 'analysis', 'manipulate_rir.py');
const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;

function sendJson(res, status, body) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(body));
}

// Saves the upload to a temp file, runs the Python analysis on it and returns the parsed JSON.
async function analyse(buffer, filename) {
  const dir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'rir-'));
  const ext = path.extname(filename).replace(/[^.\w]/g, '').slice(0, 10);
  const file = path.join(dir, `upload${ext}`);
  try {
    await fs.promises.writeFile(file, buffer);
    const stdout = await new Promise((resolve, reject) => {
      execFile(PYTHON, [SCRIPT, file], { timeout: 120000 }, (err, out, stderr) => {
        if (err) {
          if (out.trim()) {
            let result;
            try {
              result = JSON.parse(out);
            } catch {
              return reject(new Error(`Invalid analysis response: ${out.trim()}`));
            }
            if (result.error) return reject(new Error(result.error));
          }
          return reject(new Error(stderr.trim() || err.message));
        }
        resolve(out);
      });
    });
    const result = JSON.parse(stdout);
    if (result.error) throw new Error(result.error);
    return { ...result, filename };
  } finally {
    await fs.promises.rm(dir, { recursive: true, force: true });
  }
}

async function manipulateRir(buffer) {
  const dir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'rir-'));
  const input = path.join(dir, 'input.wav');
  const output = path.join(dir, 'output.wav');
  try {
    await fs.promises.writeFile(input, buffer);
    await new Promise((resolve, reject) => {
      execFile(PYTHON, [RIR_SCRIPT, input, output], { timeout: 120000 }, (err, stdout, stderr) => {
        if (err) return reject(new Error(stderr.trim() || err.message));
        resolve();
      });
    });
    return await fs.promises.readFile(output);
  } finally {
    await fs.promises.rm(dir, { recursive: true, force: true });
  }
}

function handleUpload(req, res, manipulate) {
  const chunks = [];
  let size = 0;
  let aborted = false;

  req.on('data', (chunk) => {
    if (aborted) return;
    size += chunk.length;
    if (size > MAX_UPLOAD_BYTES) {
      aborted = true;
      res.setHeader('Connection', 'close');
      return sendJson(res, 413, { error: 'File too large' });
    }
    chunks.push(chunk);
  });

  req.on('end', async () => {
    if (aborted) return;
    if (size === 0) return sendJson(res, 400, { error: 'No file received' });
    let filename = 'unknown';
    try {
      filename = decodeURIComponent(req.headers['x-filename'] || filename);
    } catch {}
    try {
      const buffer = Buffer.concat(chunks);
      if (manipulate) {
        const wav = await manipulateRir(buffer);
        res.writeHead(200, { 'Content-Type': 'audio/wav' });
        res.end(wav);
      } else {
        sendJson(res, 200, await analyse(buffer, filename));
      }
    } catch (err) {
      const action = manipulate ? 'RIR manipulation' : 'Analysis';
      console.error(`${action} failed:`, err.message);
      sendJson(res, 500, { error: `${action} failed: ${err.message}` });
    }
  });
}

http
  .createServer((req, res) => {
    if (req.method === 'POST' && req.url === '/api/analyse') return handleUpload(req, res, false);
    if (req.method === 'POST' && req.url === '/api/manipulate-rir') return handleUpload(req, res, true);
    sendJson(res, 404, { error: 'Not found' });
  })
  .listen(PORT, () => console.log(`Backend running on http://localhost:${PORT}`));
