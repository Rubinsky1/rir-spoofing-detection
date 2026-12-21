import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  // Only used for live editing. The built app talks directly to Flask.
  server: { proxy: { "/api": "http://127.0.0.1:3001" } },
});
