# Tests for the coefficient sampling in ``LinearRegression.predict_thompson``,
# which is what ``LinTS`` uses for exploration.
#
# Following Agrawal and Goyal (2013), the coefficients should be sampled from
# N(coef, v_sq * inv(A)), with A = X'X + lambda*I, so the variance of a sampled
# prediction for a row x is v_sq * x' inv(A) x, which shrinks as more data is seen.
import numpy as np
import pytest
from scipy import sparse

from contextualbandits.linreg import LinearRegression
from contextualbandits.online import LinTS

NROWS = 200
NCOLS = 4
LAMBDA = 1.0
NDRAWS = 3000


def _make_data(seed=123):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(NROWS, NCOLS))
    y = X @ np.array([0.5, -0.5, 0.2, 0.0]) + 0.3 * rng.normal(size=NROWS)
    return X, y


def _expected_variance(X, x, v_sq):
    Xa = np.c_[X, np.ones(X.shape[0])]
    A = Xa.T @ Xa
    A[np.arange(NCOLS), np.arange(NCOLS)] += LAMBDA
    xa = np.r_[x, 1.0]
    return v_sq * xa @ np.linalg.solve(A, xa)


def _make_rng(kind):
    if kind == "none":
        np.random.seed(456)
        return None
    if kind == "randomstate":
        return np.random.RandomState(456)
    return np.random.default_rng(456)


@pytest.mark.parametrize("method", ["chol", "sm"])
@pytest.mark.parametrize("precompute_ts", [False, True])
@pytest.mark.parametrize("sample_unique", [False, True])
@pytest.mark.parametrize("rng_kind", ["none", "randomstate", "generator"])
@pytest.mark.parametrize("v_sq", [1.0, 0.25])
def test_predict_thompson_variance(method, precompute_ts, sample_unique, rng_kind, v_sq):
    X, y = _make_data()
    model = LinearRegression(lambda_=LAMBDA, fit_intercept=True, method=method,
                             precompute_ts=precompute_ts, use_float=False)
    model.fit(X, y)

    x = np.full(NCOLS, 0.5)
    random_state = _make_rng(rng_kind)
    if sample_unique:
        draws = model.predict_thompson(np.tile(x, (NDRAWS, 1)), v_sq,
                                       sample_unique=True, random_state=random_state)
    else:
        draws = np.array([
            model.predict_thompson(x.reshape((1, -1)), v_sq,
                                   sample_unique=False, random_state=random_state)[0]
            for _ in range(NDRAWS)
        ])
    draws = np.asarray(draws).reshape(-1)
    assert draws.shape[0] == NDRAWS

    ratio = draws.var() / _expected_variance(X, x, v_sq)
    assert 0.9 <= ratio <= 1.1
    assert abs(draws.mean() - model.predict(x.reshape((1, -1)))[0]) < 0.05


@pytest.mark.parametrize("method", ["chol", "sm"])
@pytest.mark.parametrize("precompute_ts", [False, True])
def test_predict_thompson_variance_after_partial_fit(method, precompute_ts):
    X, y = _make_data()
    model = LinearRegression(lambda_=LAMBDA, fit_intercept=True, method=method,
                             precompute_ts=precompute_ts, use_float=False)
    model.fit(X[:50], y[:50])
    for start in range(50, NROWS, 50):
        model.partial_fit(X[start:start+50], y[start:start+50])

    x = np.full(NCOLS, 0.5)
    draws = model.predict_thompson(np.tile(x, (NDRAWS, 1)), 1.0, sample_unique=True,
                                   random_state=np.random.default_rng(789))
    ratio = np.var(draws) / _expected_variance(X, x, 1.0)
    assert 0.9 <= ratio <= 1.1


@pytest.mark.parametrize("use_float", [False, True])
@pytest.mark.parametrize("lower_value", [0.0, 1e6, -1e6, np.nan])
def test_predict_thompson_ignores_lower_triangle(use_float, lower_value):
    ### Only the upper triangle of 'XtX' is set when fitting with method="chol",
    ### the rest of the memory can hold any value.
    X, y = _make_data()
    draws = []
    for precompute_ts in [False, True]:
        model = LinearRegression(method="chol", precompute_ts=precompute_ts,
                                 use_float=use_float).fit(X, y)
        model._XtX[1, 0] = lower_value
        draws.append(model.predict_thompson(X, sample_unique=True,
                                            random_state=np.random.default_rng(456)))
    np.testing.assert_allclose(draws[0], draws[1], rtol=1e-4 if use_float else 1e-10)


@pytest.mark.parametrize("method", ["chol", "sm"])
@pytest.mark.parametrize("precompute_ts", [False, True])
@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("rows", [slice(1, 2), slice(1, 8, 2)])
def test_predict_thompson_sparse_matches_dense(method, precompute_ts, fit_intercept, rows):
    X, y = _make_data()
    model = LinearRegression(method=method, precompute_ts=precompute_ts,
                             fit_intercept=fit_intercept, use_float=False).fit(X, y)
    expected = model.predict_thompson(X[rows], sample_unique=True,
                                      random_state=np.random.default_rng(456))
    actual = model.predict_thompson(sparse.csr_matrix(X)[rows], sample_unique=True,
                                    random_state=np.random.default_rng(456))

    assert isinstance(actual, np.ndarray)
    assert actual.shape == (X[rows].shape[0],)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("api", ["decision_function", "predict"])
@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("rows", [slice(1, 2), slice(1, 8, 2)])
def test_lints_sparse_matches_dense(api, fit_intercept, rows):
    X, y = _make_data()
    actions = np.arange(X.shape[0]) % 2
    rewards = (y > 0).astype(int)
    outputs = []
    for query in (X[rows], sparse.csr_matrix(X)[rows]):
        policy = LinTS(nchoices=2, fit_intercept=fit_intercept, random_state=456)
        policy.fit(X, actions, rewards)
        outputs.append(getattr(policy, api)(query))

    expected, actual = outputs
    shape = (X[rows].shape[0], 2) if api == "decision_function" else (X[rows].shape[0],)
    assert isinstance(actual, np.ndarray)
    assert actual.shape == shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_lints_beats_random():
    nchoices, ncols, nrounds = 4, 5, 2000
    rng = np.random.default_rng(1)
    W = rng.normal(size=(nchoices, ncols))
    X = rng.normal(size=(nrounds, ncols))
    mean_reward = X @ W.T
    best = mean_reward.max(axis=1)

    policy = LinTS(nchoices=nchoices, v_sq=1.0, beta_prior=None, random_state=2)
    batch = 20
    actions = rng.integers(nchoices, size=batch)
    rewards = mean_reward[np.arange(batch), actions] + 0.1 * rng.normal(size=batch)
    policy.fit(X[:batch], actions, rewards)
    chosen = [actions]
    for start in range(batch, nrounds, batch):
        Xb = X[start:start+batch]
        a = policy.predict(Xb).astype(int)
        r = mean_reward[start + np.arange(Xb.shape[0]), a] + 0.1 * rng.normal(size=Xb.shape[0])
        policy.partial_fit(Xb, a, r)
        chosen.append(a)
    chosen = np.concatenate(chosen)

    regret_lints = (best - mean_reward[np.arange(nrounds), chosen]).sum()
    regret_random = (best - mean_reward.mean(axis=1)).sum()
    assert regret_lints < 0.2 * regret_random
