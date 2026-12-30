import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from contextualbandits.offpolicy import DoublyRobustEstimator, OffsetTree


class FixedRewards:
    def __init__(self, rewards):
        self.rewards = rewards

    def predict_proba_separate(self, X):
        return self.rewards


@pytest.mark.parametrize("as_model", [False, True], ids=["array", "model"])
@pytest.mark.parametrize("handle_invalid", [False, True])
def test_doubly_robust_costs(as_model, handle_invalid):
    pytest.importorskip("costsensitive")
    # Identity features let each regressor recover its training costs exactly.
    X = np.eye(3)
    a = np.arange(3)
    r = np.array([0, 1, 0])
    p = np.full(3, 0.5)
    rewards = np.tile([0.2, 0.8, 0.4], (3, 1))
    original = rewards.copy()
    estimator = DoublyRobustEstimator(
        LinearRegression(), FixedRewards(rewards) if as_model else rewards,
        nchoices=3, handle_invalid=handle_invalid, njobs=1,
    )
    estimator.fit(X, a, r, p)

    # Costs are negative expected rewards. Only logged actions get a correction.
    expected = np.array([[0.2, -0.8, -0.4],
                         [-0.2, -1.2, -0.4],
                         [-0.2, -0.8, 0.4]])
    np.testing.assert_allclose(estimator.oracle.decision_function(X, apply_softmax=False), expected)
    np.testing.assert_array_equal(estimator.predict(X), [1, 1, 1])
    np.testing.assert_array_equal(rewards, original)


@pytest.mark.parametrize("as_model", [False, True], ids=["array", "model"])
def test_doubly_robust_imputes_before_correction(as_model):
    pytest.importorskip("costsensitive")
    X = np.eye(3)
    rewards = np.tile([0., 1., 0.4], (3, 1))
    rewards.setflags(write=False)
    estimator = DoublyRobustEstimator(
        LinearRegression(), FixedRewards(rewards) if as_model else rewards,
        nchoices=3, random_state=1, njobs=1,
    )
    estimator.fit(X, np.arange(3), np.array([1, 0, 1]), np.full(3, 0.5))
    costs = estimator.oracle.decision_function(X, apply_softmax=False)
    # For the first logged arm, imputing u in (0, 1) gives cost u - 2.
    assert -2 < costs[0, 0] < -1
    assert -1 < costs[0, 1] < 0
    assert costs[0, 2] == pytest.approx(-0.4)


def test_offset_tree_learns_best_arm():
    pytest.importorskip("costsensitive")
    # Each arm is only rewarded in its own context, and every pair is logged.
    nchoices = 4
    contexts, a = np.divmod(np.arange(nchoices ** 2).repeat(5), nchoices)
    X = np.eye(nchoices)[contexts]
    r = (contexts == a).astype(int)
    p = np.full(a.shape[0], 1 / nchoices)
    estimator = OffsetTree(LogisticRegression(), nchoices=nchoices, njobs=1)
    estimator.fit(X, a, r, p)
    np.testing.assert_array_equal(estimator.predict(np.eye(nchoices)), np.arange(nchoices))
