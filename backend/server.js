import http from "node:http";
import { PORT } from "./src/config.js";
import { handleRequest } from "./src/routes.js";

http.createServer(handleRequest).listen(PORT, () => {
  console.log(`Backend running on http://localhost:${PORT}`);
});
