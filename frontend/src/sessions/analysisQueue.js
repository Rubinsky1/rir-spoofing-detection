/**
 * Start one prediction at a time across the sessions in this workspace.
 * Each active request loads a Python model on the server.
 */
export function createAnalysisQueue() {
  let pending = Promise.resolve();
  const waiting = new Map();

  /** Look up the task when its turn arrives, in case the file was removed. */
  function run(itemId) {
    const job = waiting.get(itemId);
    if (!job) return;
    waiting.delete(itemId);
    return job.task();
  }

  /**
   * @param {number} sessionId
   * @param {string} itemId
   * @param {() => Promise<void>} task
   */
  function enqueue(sessionId, itemId, task) {
    waiting.set(itemId, { sessionId, task });
    const result = pending.then(() => run(itemId));

    // Let the caller handle a failed upload without blocking the next one.
    pending = result.catch(() => {});
    return result;
  }

  /** Only waiting jobs can be removed. A running prediction finishes normally. */
  function removeSession(sessionId) {
    for (const [id, job] of waiting) {
      if (job.sessionId === sessionId) waiting.delete(id);
    }
  }

  return { enqueue, removeSession, removeItem: (id) => waiting.delete(id) };
}
