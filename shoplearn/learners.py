"""The three learning functions of Lab 07 (value-iteration backup, epsilon-greedy, Q-update)."""
import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2] (shape states x actions)."""
    # p_next has shape (actions, states, states): index a, s, s2.
    # Summing over s2 of P[a, s, s2] * v[s2] gives an (actions, states) array,
    # so it is transposed to (states, actions) to match reward.
    expected_next = np.einsum("ast,t->sa", p_next, v)
    return reward + gamma * expected_next


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon a uniformly random order that fits, otherwise the best order that fits."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
