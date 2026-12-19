import { useState } from "react";
import { analyseFile } from "../api/audio.js";
import {
  addSession,
  closeSession,
  initialWorkspace,
  newItem,
  updateItems,
} from "../sessions/state.js";
import { createAnalysisQueue } from "../sessions/analysisQueue.js";

/** Connect the workspace to React and send analysis results back to their file. */
export function useSessions() {
  const [queue] = useState(createAnalysisQueue);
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

  /** Discard pending uploads when closing the entire session. */
  function removeSession(id) {
    queue.removeSession(id);
    setState((current) => closeSession(current, id));
  }

  /** Remove a file from both the waiting list and the visible workspace. */
  function removeItem(sessionId, itemId) {
    queue.removeItem(itemId);
    changeItems(sessionId, (items) =>
      items.filter((item) => item.id !== itemId),
    );
  }

  /** Update only the file associated with this request. */
  function analyseItem(sessionId, item) {
    function update(patch) {
      changeItems(sessionId, (items) =>
        items.map((row) => (row.id === item.id ? { ...row, ...patch } : row)),
      );
    }

    update({ status: "analysing", result: null, error: null });
    return queue.enqueue(sessionId, item.id, async () => {
      try {
        const result = await analyseFile(item.file);
        update({ status: "done", result });
      } catch (error) {
        update({ status: "error", error: error.message });
      }
    });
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
    removeSession,
    addFiles,
    removeItem,
    analyseAll,
  };
}
