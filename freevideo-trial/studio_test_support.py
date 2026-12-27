"""Shared teardown discipline for suites that run real Studio jobs.

THE TEARDOWN CONTRACT (PR #95, the root-cause fix for the
Windows CI teardown flake): a suite that runs Studio finish
paths over a TemporaryDirectory MUST drain the Studio's tracked
job threads BEFORE the tree is removed.

The holder, named by measurement (2026-12-26, on the real
Windows stack): Studio.finish_auto_audit, the daemon-thread
tail every finish path spawns to merge the audit verdict into
job.json. It was alive at teardown in 46/46 measured iterations
across test_studio_image_stderr, test_studio_model_swap's queue
hops and test_studio_qwen_lora -- the writer is ALWAYS still
live when an undrained suite removes its tree; only runner
timing decides whether Windows answers with WinError 145
(directory not empty: the writer created a file mid-sweep) or
WinError 32 (the writer's job.json temp file still open when
the sweep reached it). Four suites wore the failure across
PRs #93/#94 before the holder was named; re-triggering CI
against it was a lottery, and the lottery is over.

PR #89 built the drain (Studio.drain_job_threads) and two
suites adopted it as copy-pasted local helpers. This module is
the ONE shared home for that pattern:

- drain_studio(app) joins the app's tracked job threads and
  fails LOUDLY (AssertionError) if any outlive the bound -- a
  writer that cannot be drained is a defect to surface, never
  a cleanup error to bury. It is a no-op for None and for a
  Studio whose registry is empty, so arming a suite that ends
  up spawning nothing costs nothing.

- arm_studio_teardown(case, resolve_app) registers the drain
  on a unittest case. Call it AFTER the case's
  TemporaryDirectory cleanup is registered: addCleanup runs
  LIFO, so the drain registered last runs FIRST, while the
  tree is still whole. resolve_app is a zero-arg callable
  evaluated at cleanup time, so suites that build their Studio
  per test method (or via __new__) arm once in setUp and drain
  whichever Studio the method left behind.

No retries, no sleeps, no ignore-errors: the drain JOINS the
writer. That is the whole mechanism.
"""
DRAIN_TIMEOUT = 120


def drain_studio(app, timeout=DRAIN_TIMEOUT):
    """Join every tracked job thread on `app` (Studio).

    Raises AssertionError when a tracked thread outlives the
    timeout: teardown must fail loudly at the drain, in the
    suite that owns the writer, instead of corrupting the
    TemporaryDirectory cleanup that follows it.
    """
    if app is None:
        return
    if not app.drain_job_threads(timeout=timeout):
        raise AssertionError(
            'Studio job threads still alive at teardown')


def wait_for_job(app, timeout=DRAIN_TIMEOUT):
    """Block until the Studio's tracked job threads finish --
    the completion EVENT (PR #89's registry, joined), never
    an iteration-count spin. The hop suites used to wait with
    `for _ in range(500): sleep(0.01)` loops: a wall-clock
    budget expressed as a count, which a loaded runner can
    exhaust before a slow job lands (the flake shape) and a
    fast machine reads as instant either way. Joining the
    registry waits for exactly the threads whose life IS the
    job -- the finish thread and the audit thread it spawns --
    and fails loudly when they outlive the timeout."""
    if not app.drain_job_threads(timeout=timeout):
        raise AssertionError(
            'Studio job threads still alive after %ss '
            '(the job never finished)' % timeout)


def arm_studio_teardown(case, resolve_app, timeout=DRAIN_TIMEOUT):
    """Register drain_studio on `case` via addCleanup.

    MUST be called after the case's TemporaryDirectory cleanup
    is registered (addCleanup is LIFO: last registered runs
    first, so the drain precedes the tree removal). `resolve_app`
    is called at cleanup time and may return None, in which case
    the drain is a no-op.
    """
    def _drain():
        drain_studio(resolve_app(), timeout=timeout)
    case.addCleanup(_drain)
    return _drain


__all__ = ['drain_studio', 'arm_studio_teardown', 'DRAIN_TIMEOUT']
