"""Internal detached runner: python3 -m worker_cli._exec <run_dir>"""
from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

from . import runner, state


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    if len(argv) < 2:
        print("usage: _exec <run_dir>", file=sys.stderr)
        return 2
    rd = Path(argv[1])
    meta = state.load_meta_from_dir(rd)
    if meta is None:
        return 2
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "pid").write_text(str(os.getpid()) + "\n", encoding="utf-8")
    meta.pid = os.getpid()
    state.save_meta(meta, rd)

    control: dict = {}

    def _handler(signum, frame):
        control["stopped"] = True
        runner._kill_group(control.get("agent_pid"), signal.SIGTERM)

    try:
        signal.signal(signal.SIGTERM, _handler)
        signal.signal(signal.SIGINT, _handler)
    except (ValueError, OSError):
        pass
    # WP3 wakeup: SIGUSR1 only sets control["steer_wake"]; the runner
    # poll loop re-checks the inbox and drains solely at a round
    # boundary, so the signal is safe at any time and cannot
    # double-drain. No-op on platforms without SIGUSR1.
    runner.install_wakeup_handler(control)

    lock = None
    if not meta.readonly:
        try:
            lock = state.acquire_workspace_lock(meta.workspace, meta.name)
        except state.LockHeldError as e:
            err = rd / f"run-{meta.round:02d}.stderr"
            try:
                err.write_text(f"worker: {e}\n", encoding="utf-8")
            except OSError:
                pass
            meta.state = "failed"
            meta.finished_at = time.time()
            state.save_meta(meta, rd)
            state.write_done(rd, {
                "state": "failed", "agent_rc": None, "verify_rc": None,
                "session_id": meta.session_id, "elapsed": 0.0,
                "finished_at": meta.finished_at, "round": meta.round,
                "name": meta.name, "error": str(e)})
            return 1
    try:
        done = runner.execute(meta, prompt=None, control=control,
                              install_signals=False, detached=True)
        return 0 if done.get("state") == "ok" else 1
    finally:
        if lock is not None:
            lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
