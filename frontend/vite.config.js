import path from "node:path";
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import { DEFAULT_API_PORT } from "../shared/audioApi.mjs";

export default defineConfig(({ mode }) => {
  // Read only the API port from the root environment for the local proxy.
  const root = path.resolve(import.meta.dirname, "..");
  const { PORT } = loadEnv(mode, root, "PORT");
  const proxy = { "/api": `http://localhost:${PORT || DEFAULT_API_PORT}` };

  return {
    plugins: [react()],
    server: { port: 5173, proxy },
    preview: { proxy },
  };
});
