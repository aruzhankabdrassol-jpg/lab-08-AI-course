"""Your three Lab 07 functions against the supplied self-checks."""
import numpy as np

from lab08_core import check_bellman_backup, check_q_learning
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_supplied_check():
    check_bellman_backup(bellman_backup)


def test_q_learning_functions_pass_supplied_check():
    check_q_learning(epsilon_greedy, q_update)


def test_q_update_changes_one_entry_only():
    mask = np.ones((3, 3), dtype=bool)
    q = np.arange(9, dtype=float).reshape(3, 3)
    before = q.copy()
    q_update(q, 0, 1, 5.0, 2, 0.5, 0.9, mask)
    changed = np.argwhere(q != before)
    assert changed.tolist() == [[0, 1]]
