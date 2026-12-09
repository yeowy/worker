# worker — unified headless coding-agent CLI

`worker` launches and manages headless coding-agent runs across multiple
harnesses (`claude`, `agy`, `muse`, `deepseek`/`pi`, `codex`) behind one
interface: unified `--harness` / `--model` / `--effort`, worktree management,
per-workspace locking, detached execution, verification, normalized JSONL
parsing, and lifecycle subcommands.

Zero dependencies: Python 3.13 standard library only.

## Install

```sh
ln -s ~/worker/bin/worker ~/.local/bin/worker
worker harnesses
```

Binary paths can be overridden with `WORKER_BIN_CLAUDE`, `WORKER_BIN_AGY`,
`WORKER_BIN_MUSE`, `WORKER_BIN_PI`, `WORKER_BIN_CODEX` (handy for tests).

## Quick start

```sh
# Foreground run with verification (defaults: muse + muse-ember-1.1-free + max effort)
worker run -v "python3 -m pytest -q" "Fix the failing parser test"

# Explicit overrides still work
worker run -H muse -m muse-ember-1.1-free -e high \
  -v "python3 -m pytest -q" "Fix the failing parser test"

# Detached run in its own worktree (branch ds/<name>)
worker start fix-parser -H claude "Fix the parser and add tests"
worker ps
worker watch fix-parser --follow
worker wait fix-parser        # prints summary, exits non-zero on failure
worker summary fix-parser
worker land fix-parser        # apply worktree changes back to main tree
```

## Commands

| Command | What it does |
|---|---|
| `worker run [OPTIONS] [PROMPT...]` | Run once, foreground (or `-d` detached) |
| `worker start <name> [OPTIONS] [PROMPT...]` | `run -d --name <name> -w <name>` shorthand (`--no-worktree` to opt out) |
| `worker ps [--all] [--json]` | Table of runs: NAME, HARNESS, MODEL, EFFORT, STATE, ELAPSED, CALLS, ERR, WORKTREE |
| `worker wait <name> [--poll <sec>]` | Block until finished, print summary, exit 0 iff agent (and verify) passed |
| `worker summary <name> [--json]` | Normalized summary incl. session id, token usage, changed files, final message |
| `worker watch <name> [-n <lines>] [--follow]` | Last N human-readable activity lines (default 25) |
| `worker logs <name> [--stderr \| --verify \| --path]` | Raw JSONL log, stderr, verify log, or run-dir path |
| `worker resume <name> [-f <file>] [-v <cmd>] [-t <sec>] [-d] [MESSAGE...]` | Continue the same session in the same workspace (round 2, 3, …) |
| `worker stop <name>` | SIGTERM the run's process group, escalate to SIGKILL after 5s, state `stopped` |
| `worker land <name> [-C <repo>] [--keep]` | Apply worktree changes onto the main tree uncommitted; drop worktree+branch on clean land |
| `worker drop <name> [-C <repo>]` | Remove `.ds-worktrees/<name>` and branch `ds/<name>` |
| `worker harnesses [--json]` | Supported harnesses, binaries, default models, readiness |

### `run` / `start` options

- `-H, --harness <claude|agy|muse|deepseek|pi|codex>` (default `muse`; `pi` aliases `deepseek`)
- `-m, --model <model>` (harness default if omitted; `muse-ember-1.1-free` for `muse`)
- `-e, --effort <none|minimal|low|medium|high|xhigh|max|ultra>`, normalized per harness (default `max` for `muse` when omitted; omitted for other harnesses)
- `-C, --dir <path>` target directory (default cwd)
- `-w, --worktree <name>` create/reuse `<repo>/.ds-worktrees/<name>` on branch `ds/<name>`
- `--from <ref>` base ref for new worktrees (default `HEAD`)
- `-f, --file <path>` prompt from file (`-` = stdin; mutually exclusive with positional prompt)
- `-v, --verify <cmd>` shell command run in the workspace after the agent exits 0
- `-t, --timeout <seconds>` wall-clock timeout; kills the process group cleanly
- `--readonly` read-only harness mode (also skips the workspace write lock)
- `-d, --detach` background via a new session; prints `[worker] detached name=… pid=… dir=…`
- `--name <id>` run name (default: `<worktree>` with `-w`, else `<harness>-<timestamp>-<4hex>`)
- `--no-repo-rules` skip auto-prepending `<repo>/.claude/ds-worker.md`
- `--append-prompt <text>` extra instructions appended to the prompt
- `--provider <provider>` provider override for `deepseek`/`pi` (default `opencode-go`)
- `--json` machine-readable output (`run`, `ps`, `summary`, `harnesses`)
- `--dry-run` print resolved command, env overrides, and workspace without executing

Example dry run:

```sh
worker run --dry-run -H deepseek -e high "test"
worker run --dry-run -H pi -m opencode/deepseek-v4.1-flash-free "test"  # splits provider/model
```

## Harnesses

| Harness | Binary | Default model | Prompt delivery | Notes |
|---|---|---|---|---|
| `claude` | `claude` | CLI default | stdin | `--dangerously-skip-permissions`, or plan mode + `Read,Glob,Grep` when `--readonly` |
| `agy` | `agy` | `gemini-4-neon` | `-p <prompt>` arg | Always prepends a direct-worker override so agent CLIs don't act as orchestrators or spawn subagents |
| `muse` | `muse` | `muse-ember-1.1-free` | `--prompt-file` | Default harness; default effort `max`; pre-generated `--session-id` so resume works; `--no-foreign-personal-context` always |
| `deepseek` / `pi` | `pi` | `deepseek-v4.1-flash` via `opencode-go` | positional arg | `--session-dir <run>/pi-sessions`; a model like `opencode/<model>` auto-splits provider/model |
| `codex` | `codex` | CLI default | stdin (`-`) | Effort via `-c model_reasoning_effort="…"` |

### Effort levels

Accepted everywhere: `none|minimal|low|medium|high|xhigh|max|ultra`. Mapping:

- **claude**: `none`→omit, `minimal`→`low`, `ultra`→`max`, else identity.
- **agy**: `minimal`→`low`, `ultra`→`max`, else identity (`none`→`none`).
- **muse**: native 1:1 via `--reasoning-effort`.
- **deepseek/pi**: `none`→`off` (`--thinking`), `ultra`→`max`, else identity.
- **codex**: `none`→omit, `ultra`→`max`, else identity.

Omitting `-e` defaults to `max` for `muse` (so `worker run "..."` and
`worker start <name> ...` use muse + `muse-ember-1.1-free` + `max` effort).
For other harnesses omitting `-e` entirely omits the flag.

### OpenCode / Muse notes

- **deepseek/pi + OpenCode Go**: the `pi` CLI talks to OpenCode Go. If
  `OPENCODE_API_KEY` is unset, `worker` injects it from `OPENCODE_GO_API_KEY`
  or `~/.config/opencode-go/api_key`. `worker harnesses` reports readiness.
- **Muse proxy**: `muse` runs against a local server; readiness checks
  `http://127.0.0.1:18421/healthz`. If that endpoint is unreachable the local
  Muse server/proxy is not running — start it, then re-check `worker harnesses`.

## Worktrees, locking, state

- Worktrees are ds-compatible: `<repo>/.ds-worktrees/<name>` on branch
  `ds/<name>`, created from `--from <ref>` (`HEAD` default), reused if present.
  `.venv`/`venv`/`.env`/`.env.local` are symlinked in; top-level
  `node_modules` becomes a real directory of per-entry symlinks (skipping
  `.vite`, `.cache`, `.vitest-cache`, `.pnpm-task-run-state*`, …); nested
  `node_modules` (depth ≤ 4) are symlinked whole.
- `worker land` commits any dirty worktree files to `ds/<name>` first, then
  3-way applies `git diff <base>..ds/<name>` onto the main tree (uncommitted).
  Clean land drops the worktree and branch (unless `--keep`); conflicts are
  reported by file and the worktree is preserved.
- Write runs take a per-workspace `flock` (keyed by the workspace's real
  path); a second writer fails fast naming the holder. `--readonly` and
  `--dry-run` skip the lock.
- State lives in `$WORKER_STATE_DIR` or `~/.cache/worker`:
  `runs/<name>/` (`meta.json`, `run-NN.jsonl`, `run-NN.stderr`, `verify.sh`,
  `verify.log`, `done.json`, `pid`, prompts) and `locks/`.
- Unless `--no-repo-rules` is given, `<workspace>/.claude/ds-worker.md` is
  prepended to the prompt when present.
- Verify commands run via `bash verify.sh` (`set -euo pipefail`) in the
  workspace after the agent exits 0; results land in `done.json` as
  `agent_rc` / `verify_rc` and drive the exit code of `run`/`wait`:
  `ok`, `failed`, `verify-fail`, `timeout`, `stopped` (plus `running`).

## Development

```sh
python3 -m unittest discover -s tests -v
```

