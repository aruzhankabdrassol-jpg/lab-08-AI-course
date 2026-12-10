"""The program as somebody else runs it: contract and failure behaviour, through the command line."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


def train(out, fee=200, days=300, seed=1, *extra):
    return run("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra)


def assert_clean_failure(result, out=None):
    assert result.returncode != 0
    assert result.stderr.strip() != ""
    assert "Traceback" not in result.stderr
    assert result.stdout == ""
    if out is not None:
        assert not Path(out).exists()


def test_train_then_evaluate(tmp_path):
    ck = tmp_path / "ck.json"
    assert train(ck, 200, 3000, 1).returncode == 0
    r = run("evaluate", ck)
    assert r.returncode == 0 and r.stderr == ""
    out = json.loads(r.stdout)  # exactly one JSON object
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"):
        assert key in out
    assert out["days_trained"] == 3000 and out["fee"] == 200 and out["seed"] == 1
    assert len(out["policy"]) == 11 and all(isinstance(a, int) for a in out["policy"])
    assert abs(out["regret"] - (out["optimum"] - out["score"])) < 1e-9
    assert out["score"] <= out["optimum"] + 1e-6
    assert len(out["q_sha256"]) == 64


def test_resume_through_the_command_line(tmp_path):
    one, a, b = tmp_path / "one.json", tmp_path / "a.json", tmp_path / "b.json"
    assert train(one, 200, 500, 2).returncode == 0
    assert train(a, 200, 180, 2).returncode == 0
    assert train(b, 200, 320, 2, "--resume", a).returncode == 0
    assert json.loads(run("evaluate", one).stdout) == json.loads(run("evaluate", b).stdout)
    assert json.loads(run("evaluate", b).stdout)["days_trained"] == 500


def test_resume_into_the_same_file(tmp_path):
    one, ck = tmp_path / "one.json", tmp_path / "ck.json"
    train(one, 200, 400, 3)
    train(ck, 200, 150, 3)
    assert train(ck, 200, 250, 3, "--resume", ck).returncode == 0
    assert one.read_bytes() == ck.read_bytes()


def test_evaluate_is_repeatable(tmp_path):
    ck = tmp_path / "ck.json"
    train(ck)
    assert run("evaluate", ck).stdout == run("evaluate", ck).stdout


def test_compare_contract_and_repeatability():
    r = run("compare", "--fee", 200, "--days", 1000, "--n-seeds", 2)
    assert r.returncode == 0 and r.stderr == ""
    out = json.loads(r.stdout)
    assert (out["fee"], out["days"], out["n_seeds"]) == (200, 1000, 2)
    assert [row["route"] for row in out["routes"]] == ["order-up-to sweep", "value iteration", "Q-learning"]
    assert all("regret_mean" in row and "score_sd" in row for row in out["routes"])
    assert run("compare", "--fee", 200, "--days", 1000, "--n-seeds", 2).stdout == r.stdout



def test_bad_arguments_for_train(tmp_path):
    out = tmp_path / "never.json"
    bad = [("--fee", -1), ("--days", 0), ("--seed", -1), ("--alpha", 0), ("--alpha", 1.5),
           ("--half-life", 0), ("--half-life", -3), ("--half-life", "nan"),
           ("--epsilon", 1.5), ("--epsilon", -0.1), ("--fee", "abc")]
    for flag, value in bad:
        args = {"--fee": 200, "--days": 10, "--seed": 1}
        extra = []
        if flag in args:
            args[flag] = value
        else:
            extra = [flag, value]
        r = run("train", "--fee", args["--fee"], "--days", args["--days"], "--seed", args["--seed"],
                "--out", out, *extra)
        assert_clean_failure(r, out)


def test_missing_arguments(tmp_path):
    out = tmp_path / "never.json"
    assert_clean_failure(run("train", "--days", 10, "--seed", 1, "--out", out), out)
    assert_clean_failure(run("train", "--fee", 1, "--days", 10, "--seed", 1), None)
    assert_clean_failure(run("evaluate"))
    assert_clean_failure(run("compare", "--fee", 1, "--days", 10))


def test_compare_needs_two_seeds():
    assert_clean_failure(run("compare", "--fee", 200, "--days", 100, "--n-seeds", 1))


def test_missing_checkpoint(tmp_path):
    out = tmp_path / "never.json"
    assert_clean_failure(train(out, 200, 10, 1, "--resume", tmp_path / "nope.json"), out)
    assert_clean_failure(run("evaluate", tmp_path / "nope.json"))


def test_damaged_checkpoints(tmp_path):
    good = tmp_path / "good.json"
    train(good)
    text = good.read_text()
    doc = json.loads(text)

    def variant(name, content):
        p = tmp_path / name
        p.write_text(content)
        return p

    damaged = {
        "truncated.json": text[: len(text) // 2],
        "empty.json": "",
        "garbage.json": "this is not json",
        "list.json": "[1, 2, 3]",
        "version.json": json.dumps({**doc, "format_version": 99}),
        "noversion.json": json.dumps({k: v for k, v in doc.items() if k != "format_version"}),
        "missingkey.json": json.dumps({k: v for k, v in doc.items() if k != "q"}),
        "badq.json": json.dumps({**doc, "q": "AAAA"}),
        "notbase64.json": json.dumps({**doc, "q": "!!!"}),
        "badday.json": json.dumps({**doc, "days_trained": doc["days_trained"] + 1}),
        "badrng.json": json.dumps({**doc, "agent_rng": {"x": 1}}),
        "badfee.json": json.dumps({**doc, "fee": -5}),
        "badalpha.json": json.dumps({**doc, "alpha": 7}),
    }
    for name, content in damaged.items():
        p = variant(name, content)
        assert_clean_failure(run("evaluate", p))
        out = tmp_path / f"out_{name}"
        assert_clean_failure(train(out, 200, 10, 1, "--resume", p), out)


def test_directory_as_checkpoint(tmp_path):
    assert_clean_failure(run("evaluate", tmp_path))


def test_resume_mismatches(tmp_path):
    ck = tmp_path / "ck.json"
    train(ck, 200, 100, 1, "--alpha", 0.4)
    out = tmp_path / "never.json"
    assert_clean_failure(train(out, 100, 10, 1, "--resume", ck), out)             # fee
    assert_clean_failure(train(out, 200, 10, 2, "--resume", ck), out)             # seed
    assert_clean_failure(train(out, 200, 10, 1, "--resume", ck, "--alpha", 0.5), out)
    assert_clean_failure(train(out, 200, 10, 1, "--resume", ck, "--half-life", 10), out)
    assert_clean_failure(train(out, 200, 10, 1, "--resume", ck, "--epsilon", 0.3), out)
    # matching settings are accepted, and so are none at all
    assert train(out, 200, 10, 1, "--resume", ck, "--alpha", 0.4).returncode == 0


def test_failed_run_leaves_the_checkpoint_untouched(tmp_path):
    ck = tmp_path / "ck.json"
    train(ck, 200, 100, 1)
    before = ck.read_bytes()
    assert_clean_failure(train(ck, 999, 10, 1, "--resume", ck))
    assert ck.read_bytes() == before


def test_unwritable_out(tmp_path):
    assert_clean_failure(train(tmp_path / "no_such_dir" / "ck.json", 200, 10, 1))
