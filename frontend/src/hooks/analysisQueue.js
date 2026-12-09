// Each HTTP analysis starts a Python process and loads the checkpoint.
// Keep one request active per page to avoid multiplying memory use.
let pending = Promise.resolve();

/** Queue a task after the preceding analysis, even if it failed. */
export function queueAnalysis(task) {
  const result = pending.then(task);

  pending = result.catch(() => {});

  return result;
}
