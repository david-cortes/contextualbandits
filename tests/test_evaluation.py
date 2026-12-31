import numpy as np
import pytest

from contextualbandits.evaluation import evaluateDoublyRobust, evaluateFullyLabeled


@pytest.fixture
def data():
    X = np.array([[1., 0.], [0., 1.], [1., 1.]])
    pred = np.array([0, 1, 1])
    a = np.array([0, 0, 1])
    r = np.array([1, 0, 0])
    p = np.array([0.5, 0.25, 0.8])
    estimates = np.array([[0.2, 0.2], [0.6, 0.7], [0.4, 0.4]])
    return pred, X, a, r, p, estimates


@pytest.mark.parametrize("handle_invalid", [False, True])
@pytest.mark.parametrize("readonly", [False, True], ids=["writable", "readonly"])
def test_doubly_robust_repeated_evaluation(data, handle_invalid, readonly):
    if handle_invalid:
        data[-1][:] = [[1., 1.], [0., 1.], [0., 0.]]
    for array in data:
        array.setflags(write=not readonly)
    first = evaluateDoublyRobust(*data, handle_invalid=handle_invalid, random_state=1)
    second = evaluateDoublyRobust(*data, handle_invalid=handle_invalid, random_state=1)
    assert second == first


@pytest.mark.parametrize("handle_invalid", [False, True])
@pytest.mark.parametrize("readonly", [False, True], ids=["writable", "readonly"])
def test_doubly_robust_preserves_inputs(data, handle_invalid, readonly):
    if handle_invalid:
        data[-1][:] = [[1., 1.], [0., 1.], [0., 0.]]
    for array in data:
        array.setflags(write=not readonly)
    originals = [array.copy() for array in data]
    evaluateDoublyRobust(*data, handle_invalid=handle_invalid)
    for array, original in zip(data, originals):
        np.testing.assert_array_equal(array, original)


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("n, expected", [(3, [1.]), (4, [0.5]), (5, [0.5, 2 / 3])])
def test_fully_labeled_final_batch(online, n, expected):
    class Policy:
        def predict(self, X):
            return np.zeros(len(X), dtype=int)

        def fit(self, X, a, r):
            if not hasattr(self, "seed"):
                self.seed = a.copy(), r.copy()
            self.last_fit = X, a, r

        partial_fit = fit

    policy = Policy()
    X = np.arange(n).reshape(-1, 1)
    y = np.eye(2)[np.arange(n) % 2]
    rewards = evaluateFullyLabeled(policy, X, y, online=online, shuffle=False, update_freq=2)

    # The first fit uses random actions. Only subsequent predictions enter the curve.
    seed_actions, seed_rewards = policy.seed
    np.testing.assert_array_equal(seed_rewards, y[np.arange(2), seed_actions])
    assert rewards.shape == (len(expected),)
    np.testing.assert_allclose(rewards, expected)
    features, actions, observed = policy.last_fit
    start = ((n - 1) // 2) * 2 if online else 0
    np.testing.assert_array_equal(features, X[start:])
    np.testing.assert_array_equal(observed, y[np.arange(start, n), actions])
