// Start a background analysis job on the backend, then poll it until done.
// The browser never waits on one long request, so it can show live progress
// and a clear error instead of an endless spinner.

const POLL_MS = 2000;
const MAX_POLL_FAILURES = 5;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function readJson(response, fallback) {
  let data;
  try {
    data = await response.json();
  } catch {
    const error = new Error(
      response.ok
        ? "The server returned an invalid response."
        : `${fallback} (HTTP ${response.status}). Is the backend running?`
    );
    error.status = response.status;
    throw error;
  }
  if (!response.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : null;
    const error = new Error(detail || `${fallback} (HTTP ${response.status}).`);
    error.status = response.status;
    throw error;
  }
  return data;
}

/**
 * startRequest: () => fetch(...) that creates the job.
 * onProgress: called with each job snapshot ({stage, stage_label, stage_index, ...}).
 * Resolves with the analysis result; rejects with a readable Error.
 */
export async function runAnalysisJob(startRequest, onProgress) {
  let response;
  try {
    response = await startRequest();
  } catch {
    throw new Error("Could not reach the backend. Is it running on port 8000?");
  }
  let job = await readJson(response, "Could not start the analysis");
  onProgress?.(job);

  let failures = 0;
  while (job.status !== "done" && job.status !== "error") {
    await sleep(POLL_MS);
    try {
      const poll = await fetch(`/api/meetings/jobs/${encodeURIComponent(job.job_id)}`, {
        cache: "no-store",
      });
      job = await readJson(poll, "Could not check the analysis");
      failures = 0;
      onProgress?.(job);
    } catch (error) {
      if (error.status === 404) throw error; // job is gone (backend restarted)
      failures += 1;
      if (failures >= MAX_POLL_FAILURES) {
        throw new Error(
          "Lost connection to the backend while analyzing. Check the backend terminal for errors, then try again.",
          { cause: error }
        );
      }
    }
  }

  if (job.status === "error") throw new Error(job.error || "Meeting analysis failed.");
  return job.result;
}
