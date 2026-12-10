# shoplearn: a shop manager that learns, saves and remembers

Lab 08 (CSS4007 Artificial Intelligence, Narxoz University). A Q-learning agent for the one-product
shop of Lab 07, as a program: it trains, saves a checkpoint, and can **resume from it in a later
session** and get exactly the table that one long session would have given.

Python **3.12**. No API key, no GPU, no notebook.

## Setup

```bash
git clone https://github.com/aruzhankabdrassol-jpg/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train, stop, resume

```bash
# 3000 days with a delivery fee of 200 tenge, seed 1
python -m shoplearn train --fee 200 --days 3000 --seed 1 --out run.ckpt

# later: 2000 more days (same fee and seed are required, settings are taken from the file)
python -m shoplearn train --fee 200 --days 2000 --seed 1 --resume run.ckpt --out run.ckpt
```

Training 3000 days and then resuming for 2000 gives the same table, bit for bit, as training 5000
days in one go. Resuming does not replay the earlier days.

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee | integer >= 0 |
| `--days` | days to train in this run | integer >= 1 |
| `--seed` | seed of the run | integer >= 0 |
| `--out` | checkpoint to write | a path |
| `--resume` | checkpoint to continue from | a path |
| `--alpha` | first step size (default 0.5) | in (0, 1] |
| `--half-life` | step-size half-life in visits (default 50) | > 0, `inf` allowed |
| `--epsilon` | exploration (default 0.2) | in [0, 1] |

## Evaluate a checkpoint

```bash
python -m shoplearn evaluate run.ckpt
```

Prints one JSON object: `days_trained`, `fee`, `seed`, `score`, `optimum`, `regret`, `policy`
(the order for stock 0..10) and `q_sha256`. The discount factor is 0.95 everywhere.

## Compare the three routes

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Order-up-to sweep, value iteration and Q-learning on the same shop, seeds `0..n-seeds-1`, one JSON
object. Wall-clock time is left out on purpose, so the same command prints the same text every time.

## When something is wrong

A missing, truncated or damaged checkpoint, an unsupported format version, a missing or out-of-range
argument, or a resume whose `--fee`, `--seed` or settings do not match the file: the program exits
with a non-zero code, prints one line starting with `error:` on standard error, shows no Python
traceback and writes nothing to `--out`. (A missing or malformed argument is reported by `argparse`
with its usage line and exit code 2.)

## Tests

```bash
python -m pytest
```

The tests that matter most are in `tests/test_resume.py`: A days followed by B days equals A + B
days (checkpoint files compared byte for byte), several splits, three sessions in a row, custom
settings, no replay of earlier days, and agreement with the supplied `run_q_learning`.
`tests/test_cli.py` runs the program as a stranger would and checks every failure above.
CI (`.github/workflows/ci.yml`) runs the tests on every push.

## Layout

```
README.md  DESIGN.md  requirements.txt  pytest.ini  lab08_core.py   (supplied, unchanged)
shoplearn/   __main__.py  learners.py  checkpoint.py  train.py
tests/       test_learners.py  test_resume.py  test_cli.py
.github/workflows/ci.yml
```

`shoplearn/learners.py` holds my three functions from Lab 07 (`bellman_backup`, `epsilon_greedy`,
`q_update`). Checkpoints are not committed.
