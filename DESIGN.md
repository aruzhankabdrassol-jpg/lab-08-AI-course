# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 x 11, `-inf` on orders that do not fit) | saved | It is the result of all earlier days; it cannot be rebuilt without replaying them. Stored as raw float64 bytes so it comes back bit for bit. |
| Visit count of every (state, action) | saved | The step size `alpha / (1 + n / half_life)` depends on it. Without it the resumed run takes bigger steps than the one-go run. |
| Shop state: stock, day of the 100-day episode, demand generator | saved | The next day's demand and the episode cut-off depend on them. |
| Exploration generator of the agent | saved | The next epsilon-greedy draw depends on it. |
| fee, seed, alpha, half-life, epsilon | saved | A resume must match them; `evaluate` reports them. |
| days trained over all sessions | saved | `evaluate` reports it; also checked against the shop's day counter. |
| format version | saved | Unknown versions are refused. |
| policy, score, optimum, regret, `q_sha256` | recomputed by `evaluate` | They are functions of the Q table and the fee; storing them could only make them disagree with it. |
| discount factor 0.95 | constant in the code | The assignment fixes it. |

The program is deterministic, so I could save only the fee, the seed and the number of days and
replay them. I do not, for three reasons. Replaying costs time proportional to *all* days so far
every session, while resuming costs only the new days; the assignment forbids replay. A replay is
only valid while the code and the random-number stream stay exactly the same, so a checkpoint
would silently change meaning after any edit to the learner or a numpy upgrade. And a replayed
run could not be resumed with changed settings checked against what was actually used.

## 2. Tools and storage

- **Checkpoint format: JSON, arrays as base64 of float64 bytes.** Alternative: `pickle` or
  `np.savez`. JSON is readable, loading it cannot run code (pickle can), and the raw bytes keep
  the table exact. A truncated file is a JSON error, so damage is easy to detect.
- **Command line library: `argparse`.** Alternative: `click` or `typer`. `argparse` is in the
  standard library, so there is nothing more to pin, and it already gives short messages
  and the exit code 2 for malformed arguments.
- **Test tool: `pytest`.** Alternative: `unittest`. Plain `assert`, the `tmp_path` fixture for
  temporary files, and the same tool in CI.
- **Dependency pinning: `requirements.txt` with `==` versions.** Alternative: `uv` with `uv.lock`.
  The program needs only numpy (and pytest for tests); one file with two exact versions is the
  smallest thing that a stranger can install with `pip` in a fresh environment.
- **CI: GitHub Actions** (Python 3.12, install the pinned requirements, run `pytest` on every
  push). Alternative: running the tests by hand before pushing, which is exactly what a CI run
  replaces; it also catches a missing dependency in `requirements.txt`.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint file missing | `error:` line, exit 1, `--out` not written | `test_missing_checkpoint` |
| Checkpoint truncated, not JSON, wrong version, missing keys, impossible contents | same | `test_damaged_checkpoints` |
| Argument missing or out of range | same (`argparse` for missing and malformed: usage line, exit 2) | `test_bad_arguments_for_train`, `test_missing_arguments` |
| Resume with a different fee, seed or setting | same | `test_resume_mismatches` |
| `--out` cannot be written | same; the write goes to a temporary file first and is renamed, so a failed run never leaves a half-written or changed checkpoint | `test_unwritable_out`, `test_failed_run_leaves_the_checkpoint_untouched` |

**A failure the program does not handle:** a checkpoint edited by hand into something that is
still consistent (right shape, finite numbers, matching day counter) but wrong, for example with
changed Q values. It loads without an error and the run continues from the wrong table. Handling
it would take a checksum stored inside the file and verified on load; that catches accidental
corruption but not a deliberate edit, since whoever edits the table can also recompute the
checksum.
## 4. AI use

**Tools: Claude.

**ow I used Claude: as a consultant and an auxiliary tool.I used it to check syntax, formulas, and calculations, and for step-by-step tips on GitHub.
**I did not share my data or answers with other students.
