import path from "node:path";
import { DEFAULT_API_PORT } from "../../shared/audioApi.mjs";

// Python resolves the model and analysis packages from the repository root.
export const ROOT_DIR = path.resolve(import.meta.dirname, "../..");
export const PORT = process.env.PORT || DEFAULT_API_PORT;
export const PYTHON =
  process.env.PYTHON || (process.platform === "win32" ? "python" : "python3");
export const PYTHON_TIMEOUT_MS = 120_000;
