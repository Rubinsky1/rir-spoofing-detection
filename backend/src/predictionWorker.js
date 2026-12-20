import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { isPrediction } from "../../shared/audioApi.mjs";
import { PYTHON, PYTHON_TIMEOUT_MS, ROOT_DIR } from "./config.js";

const IDLE_MS = 60_000;

/** @typedef {import("../../shared/audioApi.mjs").Prediction} Prediction */

/**
 * Use the same error codes as a single prediction so HTTP errors stay consistent.
 * @param {string} message
 * @param {number | null} code
 */
function failure(message, code) {
  return Object.assign(new Error(message), { code });
}

/** Run one local Python process. Only the server writes paths to its input. */
function startWorker() {
  const child = spawn(PYTHON, ["-m", "analysis", "batch", "--stdin"], {
    cwd: ROOT_DIR,
    env: { ...process.env, PYTHONIOENCODING: "utf-8" },
    stdio: ["pipe", "pipe", "inherit"],
    windowsHide: true,
  });
  const lines = createInterface({ input: child.stdout });

  /** @type {{resolve: (value: Prediction) => void, reject: (error: Error) => void} | null} */
  let active = null;
  /** @type {NodeJS.Timeout | undefined} */
  let timer;

  /** Discard a failed worker so a late reply cannot reach the next request. */
  function stop(error = new Error("Prediction worker stopped.")) {
    clearTimeout(timer);
    if (worker?.child === child) worker = null;
    active?.reject(error);
    active = null;
    if (child.exitCode === null && !child.killed) child.kill();
  }

  child.once("error", stop);
  child.stdin.on("error", stop);
  lines.on("error", stop);
  child.once("close", (code) =>
    stop(failure("Prediction worker exited.", code)),
  );

  // A bad recording is a valid reply. Only protocol errors stop the process.
  lines.on("line", (line) => {
    if (!active) return stop();
    try {
      const result = JSON.parse(line);
      if (isPrediction(result)) active.resolve(result);
      else if (result?.code === 2 || result?.code === 1)
        active.reject(failure(result.error, result.code));
      else return stop(new Error("Invalid prediction worker reply."));
    } catch {
      return stop(new Error("Invalid JSON from prediction worker."));
    }
    active = null;
    clearTimeout(timer);
    timer = setTimeout(stop, IDLE_MS);
  });

  /**
   * Send a single path. JSON quoting preserves Windows backslashes and spaces.
   * @param {string} file
   * @returns {Promise<Prediction>}
   */
  function predict(file) {
    clearTimeout(timer);
    return new Promise((resolve, reject) => {
      active = { resolve, reject };
      timer = setTimeout(
        () => stop(new Error("Prediction timed out.")),
        PYTHON_TIMEOUT_MS,
      );
      child.stdin.write(JSON.stringify(file) + "\n");
    });
  }

  return { child, predict };
}

/** @type {ReturnType<typeof startWorker> | null} */
let worker = null;
let pending = Promise.resolve();

/**
 * Queue requests from different browser tabs. Each reply belongs to one file.
 * @param {string} file
 */
export function predictWithWorker(file) {
  const result = pending.then(() => {
    worker ??= startWorker();
    return worker.predict(file);
  });
  // A failed prediction should leave the queue usable.
  pending = result.then(
    () => {},
    () => {},
  );
  return result;
}
