import { useState } from "react";
import { analyseFile } from "../api/audio.js";
import {
  addSession,
  closeSession,
  initialWorkspace,
  isBusy,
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
  function addFiles(files) {
    const added = files.map(newItem);
    changeItems(activeId, (items) => [...items, ...added]);
  }

  /** Discard pending uploads when closing the entire session. */
  function removeSession(id) {
    queue.removeSession(id);
    setState((current) => closeSession(current, id));
  }

  /** Remove a file from both the waiting list and the visible workspace. */
  function removeItem(itemId) {
    queue.removeItem(itemId);
    changeItems(activeId, (items) =>
      items.filter((item) => item.id !== itemId),
    );
  }

  /** Update only the file associated with this request. */
  function analyseItem(item) {
    function update(patch) {
      changeItems(activeId, (items) =>
        items.map((row) => (row.id === item.id ? { ...row, ...patch } : row)),
      );
    }

    update({ status: "queued", result: null, error: null });
    return queue.enqueue(activeId, item.id, async () => {
      try {
        const result = await analyseFile(item.file, (upload) =>
          update({ status: "analysing", upload }),
        );
        update({ status: "done", result });
      } catch (error) {
        update({ status: "error", error: error.message, upload: undefined });
      }
    });
  }

  /** Mark the full selection as busy while the requests run one at a time. */
  function analyseAll() {
    const ready = activeSession.items.filter((item) => !isBusy(item));
    return Promise.all(ready.map(analyseItem));
  }

  return {
    sessions,
    activeSession,
    selectSession: (id) =>
      setState((current) => ({ ...current, activeId: id })),
    addSession: () => setState(addSession),
    removeSession,
    addFiles,
    removeItem,
    analyseAll,
  };
}
