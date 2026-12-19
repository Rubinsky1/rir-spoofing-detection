import { useState } from "react";
import { analyseFile } from "../api/audio";
import {
  addSession,
  closeSession,
  initialWorkspace,
  newItem,
  updateItems,
} from "../sessions/state.js";
import { queueAnalysis } from "./analysisQueue.js";

/** Connect the workspace to React and send analysis results back to their file. */
export function useSessions() {
  const [state, setState] = useState(initialWorkspace);
  const { sessions, activeId } = state;
  const activeSession = sessions.find((session) => session.id === activeId);

  /** Apply changes to the latest file list, even after switching sessions. */
  function changeItems(sessionId, change) {
    setState((current) => updateItems(current, sessionId, change));
  }

  /** Create IDs once, outside the state updater that React may call twice. */
  function addFiles(sessionId, files) {
    const added = files.map(newItem);
    changeItems(sessionId, (items) => [...items, ...added]);
  }

  /** Update only the file associated with this request. */
  async function analyseItem(sessionId, item) {
    function update(patch) {
      changeItems(sessionId, (items) =>
        items.map((row) => (row.id === item.id ? { ...row, ...patch } : row)),
      );
    }

    update({ status: "analysing", result: null, error: null });
    try {
      const result = await queueAnalysis(() => analyseFile(item.file));
      update({ status: "done", result });
    } catch (error) {
      update({ status: "error", error: error.message });
    }
  }

  /** Mark the full selection as busy while the requests run one at a time. */
  function analyseAll(session) {
    const ready = session.items.filter((item) => item.status !== "analysing");
    return Promise.all(ready.map((item) => analyseItem(session.id, item)));
  }

  return {
    sessions,
    activeSession,
    setActiveId: (id) => setState((current) => ({ ...current, activeId: id })),
    addSession: () => setState(addSession),
    removeSession: (id) => setState((current) => closeSession(current, id)),
    addFiles,
    removeItem: (sessionId, itemId) =>
      changeItems(sessionId, (items) =>
        items.filter((item) => item.id !== itemId),
      ),
    analyseAll,
  };
}
