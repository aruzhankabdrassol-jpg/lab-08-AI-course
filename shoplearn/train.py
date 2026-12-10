"""The three commands: train (with resume), evaluate, compare."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from lab08_core import (InventoryEnv, compare_strategies, greedy_policy, legal_mask,
                        run_value_iteration, score_policy)

from . import checkpoint
from .checkpoint import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, GAMMA, Session,
                         UserError, make_params)
from .learners import bellman_backup, epsilon_greedy, q_update


# ---------------------------------------------------------------- argument checks
def _check_int(name: str, value, low: int) -> None:
    if value is None or value < low:
        raise UserError(f"--{name} must be an integer >= {low}, got {value}")


def _check_settings(alpha, half_life, epsilon) -> None:
    if alpha is not None and not (0 < alpha <= 1):
        raise UserError(f"--alpha must be in (0, 1], got {alpha}")
    if half_life is not None and not (half_life > 0):  # inf is allowed, nan is not
        raise UserError(f"--half-life must be > 0 (or inf), got {half_life}")
    if epsilon is not None and not (0 <= epsilon <= 1):
        raise UserError(f"--epsilon must be in [0, 1], got {epsilon}")


# ---------------------------------------------------------------- the learning loop
def new_session(fee: int, seed: int, alpha: float, half_life: float, epsilon: float) -> Session:
    """A fresh session, built exactly as ``run_q_learning`` builds its own state."""
    params = make_params(fee)
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return Session(fee, seed, alpha, half_life, epsilon, 0, q, np.zeros(mask.shape), env, rng)


def run_days(s: Session, days: int) -> None:
    """Advance the session by ``days`` days. The body is the loop of ``run_q_learning``."""
    mask = legal_mask(s.env.params)
    state = s.env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(s.q, state, s.epsilon, mask, s.rng))
        next_state, reward, terminated, truncated, _ = s.env.step(action)
        step = s.alpha / (1.0 + s.visits[state, action] / s.half_life)
        s.visits[state, action] += 1
        q_update(s.q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = s.env.reset()  # seed=None keeps the demand stream going
    s.days_trained += days


def run_training(fee, days, seed, out, resume=None, alpha=None, half_life=None, epsilon=None) -> Session:
    """Validate, train (fresh or resumed) and write the checkpoint. Nothing is written on error."""
    _check_int("fee", fee, 0)
    _check_int("days", days, 1)
    _check_int("seed", seed, 0)
    _check_settings(alpha, half_life, epsilon)
    if resume is None:
        s = new_session(fee, seed,
                        DEFAULT_ALPHA if alpha is None else alpha,
                        DEFAULT_HALF_LIFE if half_life is None else half_life,
                        DEFAULT_EPSILON if epsilon is None else epsilon)
    else:
        s = checkpoint.load(resume)
        if s.fee != fee:
            raise UserError(f"--fee {fee} does not match the checkpoint (fee {s.fee})")
        if s.seed != seed:
            raise UserError(f"--seed {seed} does not match the checkpoint (seed {s.seed})")
        for name, given, saved in (("alpha", alpha, s.alpha), ("half-life", half_life, s.half_life),
                                   ("epsilon", epsilon, s.epsilon)):
            if given is not None and given != saved:
                raise UserError(f"--{name} {given} does not match the checkpoint ({name} {saved})")
    run_days(s, days)
    checkpoint.save(out, s)
    return s


def q_sha256(q: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate_file(path: str) -> dict:
    s = checkpoint.load(path)
    params = make_params(s.fee)
    mask = legal_mask(params)
    policy = greedy_policy(s.q, mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": s.days_trained, "fee": s.fee, "seed": s.seed,
        "alpha": s.alpha, "half_life": s.half_life, "epsilon": s.epsilon,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(s.q),
    }


# ---------------------------------------------------------------- compare
def compare_rows(fee: int, days: int, n_seeds: int) -> dict:
    _check_int("fee", fee, 0)
    _check_int("days", days, 1)
    _check_int("n-seeds", n_seeds, 2)
    cmp = compare_strategies(make_params(fee), GAMMA, backup=bellman_backup,
                             choose_action=epsilon_greedy, update=q_update,
                             q_steps=days, seeds=tuple(range(n_seeds)))
    routes = []
    for row in cmp.rows():
        row = dict(row)
        row.pop("seconds_per_run")  # wall-clock time differs run to run; the output must not
        routes.append(row)
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": cmp.optimum, "routes": routes}


# ---------------------------------------------------------------- command entry points
def cmd_train(args) -> None:
    run_training(args.fee, args.days, args.seed, args.out, args.resume,
                 args.alpha, args.half_life, args.epsilon)


def cmd_evaluate(args) -> None:
    print(json.dumps(evaluate_file(args.file)))


def cmd_compare(args) -> None:
    print(json.dumps(compare_rows(args.fee, args.days, args.n_seeds)))
