import { ANALYSE_PATH } from "../../../shared/audioApi.mjs";
import { useCallback, useState } from "react";
import { queueAnalysis } from "./analysisQueue";

let counter = 0;

/** Create an empty, uniquely named analysis session. */
function newSession() {
  counter += 1;
  return { id: crypto.randomUUID(), name: `Session ${counter}`, items: [] };
}

/** Keep the uploaded file and its analysis state together. */
function newItem(file) {
  return {
    id: crypto.randomUUID(),
    file,
    status: "idle",
    result: null,
    error: null,
  };
}

/** Derive the session status from its items, prioritizing active analysis. */
export function sessionStatus(session) {
  const { items } = session;
  if (items.some((item) => item.status === "analysing")) return "analysing";
  if (items.some((item) => item.status === "error")) return "error";
  if (items.length > 0 && items.every((item) => item.status === "done"))
    return "done";
  return "idle";
}

/** Manage sessions, files and analysis requests for the application. */
export function useSessions() {
  const [sessions, setSessions] = useState(() => [newSession()]);
  const [activeId, setActiveId] = useState(() => sessions[0].id);

  // Update only the matching item so responses from other sessions stay intact.
  const updateItem = useCallback((sessionId, itemId, patch) => {
    setSessions((list) =>
      list.map((session) =>
        session.id === sessionId
          ? {
              ...session,
              items: session.items.map((item) =>
                item.id === itemId ? { ...item, ...patch } : item,
              ),
            }
          : session,
      ),
    );
  }, []);

  const addSession = useCallback(() => {
    const session = newSession();
    setSessions((list) => [...list, session]);
    setActiveId(session.id);
  }, []);

  const removeSession = useCallback(
    (id) => {
      const rest = sessions.filter((session) => session.id !== id);
      if (rest.length === 0) {
        const session = newSession();
        setSessions([session]);
        setActiveId(session.id);
        return;
      }

      setSessions(rest);
      if (id === activeId) setActiveId(rest[rest.length - 1].id);
    },
    [sessions, activeId],
  );

  const addFiles = useCallback((sessionId, files) => {
    const items = files.map(newItem);
    setSessions((list) =>
      list.map((session) =>
        session.id === sessionId
          ? { ...session, items: [...session.items, ...items] }
          : session,
      ),
    );
  }, []);

  const removeItem = useCallback((sessionId, itemId) => {
    setSessions((list) =>
      list.map((session) =>
        session.id === sessionId
          ? { ...session, items: session.items.filter((i) => i.id !== itemId) }
          : session,
      ),
    );
  }, []);

  const analyseItem = useCallback(
    async (sessionId, item) => {
      updateItem(sessionId, item.id, {
        status: "analysing",
        result: null,
        error: null,
      });
      try {
        const result = await queueAnalysis(async () => {
          const response = await fetch(ANALYSE_PATH, {
            method: "POST",
            headers: { "X-Filename": encodeURIComponent(item.file.name) },
            body: item.file,
          });
          const data = await response.json();
          if (!response.ok) throw new Error(data.error || "Analysis failed");

          return data;
        });

        updateItem(sessionId, item.id, { status: "done", result: result });
      } catch (err) {
        updateItem(sessionId, item.id, { status: "error", error: err.message });
      }
    },
    [updateItem],
  );

  // Mark all queued items as analysing before sending requests one at a time.
  const analyseAll = useCallback(
    (session) =>
      Promise.all(
        session.items
          .filter((item) => item.status !== "analysing")
          .map((item) => analyseItem(session.id, item)),
      ),
    [analyseItem],
  );

  const activeSession = sessions.find((session) => session.id === activeId);

  return {
    sessions,
    activeSession,
    setActiveId,
    addSession,
    removeSession,
    addFiles,
    removeItem,
    analyseAll,
  };
}
