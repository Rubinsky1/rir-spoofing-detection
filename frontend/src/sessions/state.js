/**
 * @typedef {"idle" | "queued" | "analysing" | "done" | "error"} Status
 * @typedef {object} Item
 * @property {string} id
 * @property {File} file
 * @property {Status} status
 * @property {number} [upload] Fraction sent while the browser is uploading.
 * @property {import("../api/contract.js").Prediction | null} result
 * @property {string | null} error
 *
 * @typedef {{id: number, name: string, items: Item[]}} Session
 * @typedef {{sessions: Session[], activeId: number, nextId: number}} Workspace
 */

/**
 * Assign numbers from the current state so rendering twice cannot skip a number.
 * @param {Workspace} state
 * @returns {Workspace}
 */
export function addSession(state) {
  const id = state.nextId;
  const session = { id, name: `Session ${id}`, items: [] };
  return {
    sessions: [...state.sessions, session],
    activeId: id,
    nextId: id + 1,
  };
}

/** Start with one empty session selected. */
export function initialWorkspace() {
  return addSession({ sessions: [], activeId: 0, nextId: 1 });
}

/**
 * Select the last remaining session after closing the active session. Always keep one open.
 * @param {Workspace} state
 * @param {number} id
 * @returns {Workspace}
 */
export function closeSession(state, id) {
  const sessions = state.sessions.filter((session) => session.id !== id);
  if (!sessions.length) return addSession({ ...state, sessions });

  const activeId = id === state.activeId ? sessions.at(-1).id : state.activeId;
  return { ...state, sessions, activeId };
}

/**
 * Give duplicate filenames separate IDs so each analysis updates the right row.
 * @param {File} file
 * @returns {Item}
 */
export function newItem(file) {
  return {
    id: crypto.randomUUID(),
    file,
    status: "idle",
    result: null,
    error: null,
  };
}

/**
 * Change only the requested session. A late response cannot reopen a closed one.
 * @param {Workspace} state
 * @param {number} sessionId
 * @param {(items: Item[]) => Item[]} change
 * @returns {Workspace}
 */
export function updateItems(state, sessionId, change) {
  const sessions = state.sessions.map((session) => {
    if (session.id !== sessionId) return session;
    return { ...session, items: change(session.items) };
  });
  return { ...state, sessions };
}

/**
 * Keep a queued file busy until its turn in the shared queue.
 * @param {Item} item
 */
export function isBusy(item) {
  return item.status === "queued" || item.status === "analysing";
}

/**
 * Count only files submitted for analysis. New files can arrive mid-run.
 * @param {Item[]} items
 */
export function batchProgress(items) {
  const submitted = items.filter((item) => item.status !== "idle");
  const total = submitted.length;
  const finished = total - submitted.filter(isBusy).length;
  const failed = submitted.filter((item) => item.status === "error").length;
  return { total, finished, failed };
}

/**
 * Show ongoing work before any errors from earlier files.
 * @param {Session} session
 * @returns {Status}
 */
export function sessionStatus({ items }) {
  if (items.some(isBusy)) return "analysing";
  if (items.some((item) => item.status === "error")) return "error";
  if (items.length && items.every((item) => item.status === "done"))
    return "done";
  return "idle";
}
