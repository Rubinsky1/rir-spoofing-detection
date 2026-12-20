import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { PYTHON, PYTHON_TIMEOUT_MS, ROOT_DIR } from "./config.js";
import { predictWithWorker } from "./predictionWorker.js";

const execute = promisify(execFile);

/**
 * Run one analysis command. Passing arguments separately keeps paths with spaces intact.
 * @param {"predict" | "apply-rir"} command
 * @param {...string} paths
 */
export async function runAnalysis(command, ...paths) {
  const { stdout } = await execute(
    PYTHON,
    ["-m", "analysis", command, ...paths],
    { cwd: ROOT_DIR, timeout: PYTHON_TIMEOUT_MS, encoding: "utf8" },
  );

  return stdout;
}

/**
 * Start a fresh interpreter by default. Reuse is optional for longer queues.
 * @param {string} file
 */
export async function predictFile(file) {
  if (process.env.RIR_REUSE_MODEL === "1") return predictWithWorker(file);
  const stdout = await runAnalysis("predict", file);
  return JSON.parse(stdout);
}
