"""The part that remembers: training A days and resuming B days equals training A + B days."""
import json
from pathlib import Path

import numpy as np

from lab08_core import InventoryEnv, greedy_policy, legal_mask, run_q_learning, score_policy
from shoplearn import checkpoint
from shoplearn.checkpoint import GAMMA, make_params
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.train import evaluate_file, run_training


def _one_go(tmp_path, fee, seed, days, name="one.json", **kw):
    out = str(Path(tmp_path) / name)
    run_training(fee, days, seed, out, **kw)
    return out


def _split(tmp_path, fee, seed, parts, **kw):
    """Train parts[0] days, then resume for each further part. Returns the last file."""
    path = None
    for i, days in enumerate(parts):
        out = str(Path(tmp_path) / f"part{i}.json")
        run_training(fee, days, seed, out, resume=path, **kw)
        path = out
    return path


def _same_file(a, b):
    return Path(a).read_bytes() == Path(b).read_bytes()


def test_resume_equals_one_go_for_many_splits(tmp_path):
    for fee, seed, a, b in [(0, 0, 1, 1), (200, 3, 30, 70), (200, 3, 99, 2), (50, 7, 100, 100),
                            (400, 1, 137, 263), (200, 5, 250, 1), (0, 2, 7, 1000)]:
        one = _one_go(tmp_path, fee, seed, a + b)
        two = _split(tmp_path, fee, seed, [a, b])
        assert _same_file(one, two), (fee, seed, a, b)
        assert evaluate_file(one)["q_sha256"] == evaluate_file(two)["q_sha256"]


def test_three_sessions_equal_one_go(tmp_path):
    one = _one_go(tmp_path, 200, 4, 450)
    three = _split(tmp_path, 200, 4, [99, 101, 250])
    assert _same_file(one, three)


def test_resume_with_custom_settings(tmp_path):
    kw = dict(alpha=0.3, half_life=float("inf"), epsilon=0.1)
    one = _one_go(tmp_path, 100, 9, 333, **kw)
    two = _split(tmp_path, 100, 9, [111, 222], **kw)
    assert _same_file(one, two)
    # resumed with no settings given: the saved ones apply
    first = _split(tmp_path, 100, 9, [111], **kw)
    out = str(Path(tmp_path) / "resumed.json")
    run_training(100, 222, 9, out, resume=first)
    assert _same_file(one, out)


def test_resuming_does_not_replay_earlier_days(tmp_path):
    first = _one_go(tmp_path, 200, 1, 500)
    calls = [0]
    original = InventoryEnv.step

    def counting(self, action):
        calls[0] += 1
        return original(self, action)

    InventoryEnv.step = counting
    try:
        run_training(200, 25, 1, str(Path(tmp_path) / "r.json"), resume=first)
    finally:
        InventoryEnv.step = original
    assert calls[0] == 25


def test_matches_the_supplied_run_q_learning(tmp_path):
    for fee, seed, a, b in [(0, 0, 1500, 2500), (200, 1, 777, 3223)]:
        path = _split(tmp_path, fee, seed, [a, b])
        s = checkpoint.load(path)
        params = make_params(fee)
        ref = run_q_learning(params, GAMMA, a + b, seed, epsilon_greedy, q_update)
        policy = greedy_policy(s.q, legal_mask(params))
        assert np.array_equal(policy.probs, ref.policy.probs)
        assert score_policy(params, policy, GAMMA) == ref.score


def test_same_command_same_file(tmp_path):
    a = _one_go(tmp_path, 200, 11, 400, name="a.json")
    b = _one_go(tmp_path, 200, 11, 400, name="b.json")
    assert _same_file(a, b)


def test_different_seeds_differ(tmp_path):
    a = _one_go(tmp_path, 200, 1, 400, name="a.json")
    b = _one_go(tmp_path, 200, 2, 400, name="b.json")
    assert evaluate_file(a)["q_sha256"] != evaluate_file(b)["q_sha256"]


def test_checkpoint_round_trip_is_exact(tmp_path):
    path = _one_go(tmp_path, 200, 1, 250)
    s = checkpoint.load(path)
    assert np.isneginf(s.q[~legal_mask(make_params(200))]).all()
    again = str(Path(tmp_path) / "again.json")
    checkpoint.save(again, s)
    assert _same_file(path, again)
    assert json.loads(Path(path).read_text())["days_trained"] == 250
