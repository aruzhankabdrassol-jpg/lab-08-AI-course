"""Saving and loading a training session.

The checkpoint is one JSON file. Arrays are stored as base64 of their raw little-endian float64
bytes, so a round trip is exact (including -inf for orders that do not fit).
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import tempfile
from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

FORMAT_VERSION = 1
GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


class UserError(Exception):
    """Something the person running the program can fix; shown as one line, no traceback."""


def make_params(fee: int) -> ShopParams:
    return ShopParams(order_fixed_cost=fee)


@dataclass
class Session:
    """Everything the next training day depends on."""

    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    rng: np.random.Generator  # the agent's own exploration stream


def _encode(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f8").tobytes()).decode("ascii")


def _decode(text, shape) -> np.ndarray:
    raw = base64.b64decode(text, validate=True)
    if len(raw) != 8 * shape[0] * shape[1]:
        raise ValueError("array has the wrong size")
    return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float64)


def save(path: str, s: Session) -> None:
    """Write the checkpoint atomically: a failure never leaves a half-written file at ``path``."""
    doc = {
        "format_version": FORMAT_VERSION,
        "fee": s.fee, "seed": s.seed, "alpha": s.alpha, "half_life": s.half_life,
        "epsilon": s.epsilon, "days_trained": s.days_trained,
        "q": _encode(s.q), "visits": _encode(s.visits),
        "env": s.env.get_state(), "agent_rng": s.rng.bit_generator.state,
    }
    directory = os.path.dirname(os.path.abspath(path))
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".ckpt-", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, sort_keys=True)
        os.replace(tmp, path)
        tmp = None
    except OSError as exc:
        raise UserError(f"cannot write {path}: {exc.strerror or exc}") from None
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.remove(tmp)


def _int(value, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError("bad integer")
    return value


def _num(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("bad number")
    return float(value)


def load(path: str) -> Session:
    """Read and fully validate a checkpoint. Raises ``UserError`` for anything wrong with it."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except FileNotFoundError:
        raise UserError(f"checkpoint not found: {path}") from None
    except OSError as exc:
        raise UserError(f"cannot read checkpoint {path}: {exc.strerror or exc}") from None
    except (ValueError, RecursionError):
        raise UserError(f"checkpoint {path} is damaged (not valid JSON, or truncated)") from None

    if not isinstance(doc, dict):
        raise UserError(f"checkpoint {path} is damaged (unexpected content)")
    version = doc.get("format_version")
    if isinstance(version, bool) or version != FORMAT_VERSION:
        raise UserError(f"checkpoint {path} has an unsupported format version: {version!r}")

    try:
        fee, seed = _int(doc["fee"], 0), _int(doc["seed"], 0)
        days = _int(doc["days_trained"], 1)
        alpha, half_life, epsilon = _num(doc["alpha"]), _num(doc["half_life"]), _num(doc["epsilon"])
        if not (0 < alpha <= 1 and half_life > 0 and 0 <= epsilon <= 1):
            raise ValueError("settings out of range")
        params = make_params(fee)
        mask = legal_mask(params)
        q = _decode(doc["q"], mask.shape)
        visits = _decode(doc["visits"], mask.shape)
        if not (np.isfinite(q[mask]).all() and np.isneginf(q[~mask]).all()):
            raise ValueError("q table has impossible entries")
        if not (np.isfinite(visits).all() and (visits >= 0).all()):
            raise ValueError("visit counts have impossible entries")
        env = InventoryEnv(params)
        env.set_state(doc["env"])
        state = env.get_state()
        if state["stock"] is None or state["rng"] is None:
            raise ValueError("shop state is empty")
        if state["day"] != days % params.horizon:
            raise ValueError("shop day does not match days trained")
        rng = np.random.default_rng(0)
        rng.bit_generator.state = doc["agent_rng"]
    except (KeyError, TypeError, ValueError, OverflowError, binascii.Error):
        raise UserError(f"checkpoint {path} is damaged (contents are inconsistent)") from None
    return Session(fee, seed, alpha, half_life, epsilon, days, q, visits, env, rng)
