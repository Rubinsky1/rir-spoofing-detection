import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { isPrediction } from "../../shared/audioApi.mjs";
import { runAnalysis } from "./python.js";

/**
 * Give each upload a private directory. Read all results before deleting it.
 * @template T
 * @param {(directory: string) => Promise<T>} task
 * @returns {Promise<T>}
 */
async function withTemporaryDirectory(task) {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), "rir-"));

  try {
    return await task(directory);
  } finally {
    await fs.rm(directory, { recursive: true, force: true });
  }
}

/**
 * Score an upload and put its original display name back in the result.
 * @param {Buffer} buffer
 * @param {string} filename
 */
export async function analyse(buffer, filename) {
  // Only a short extension from the browser is ever used in a filesystem path.
  const extension = path
    .extname(filename)
    .replace(/[^.\w]/g, "")
    .slice(0, 10);

  return withTemporaryDirectory(async (directory) => {
    const file = path.join(directory, `upload${extension}`);
    await fs.writeFile(file, buffer);

    const stdout = await runAnalysis("predict", file);
    const result = JSON.parse(stdout);
    if (!isPrediction(result))
      throw new Error("Invalid prediction from Python.");

    return { ...result, filename };
  });
}

/**
 * Return a WAV with the measured room response added.
 * @param {Buffer} buffer
 */
export async function manipulateRir(buffer) {
  return withTemporaryDirectory(async (directory) => {
    const input = path.join(directory, "input.wav");
    const output = path.join(directory, "output.wav");

    await fs.writeFile(input, buffer);
    await runAnalysis("apply-rir", input, output);

    return fs.readFile(output);
  });
}
