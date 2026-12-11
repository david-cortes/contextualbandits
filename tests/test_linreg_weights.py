# Tests for ``LinearRegression`` with ``sample_weight``: the fitted coefficients
# should match the closed-form weighted ridge solution
#   inv(X'WX + lambda*I) X'Wy
# (with the intercept as an extra unregularized column, as the library does when
# fitting from the X'X matrix), and integer weights should be equivalent to
# repeating each row that many times.
import numpy as np
import pytest
from scipy import sparse

from contextualbandits.linreg import LinearRegression
from contextualbandits.online import LogisticUCB

NROWS = 40
NCOLS = 3
LAMBDA = 1.0


def _make_data(seed=123):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(NROWS, NCOLS))
    y = X @ np.array([1.0, -2.0, 0.5]) + 1.0 + 0.1 * rng.normal(size=NROWS)
    w = rng.uniform(0.1, 3.0, size=NROWS)
    return X, y, w


def _weighted_ridge(X, y, w, fit_intercept, regularize_intercept=False):
    if fit_intercept:
        X = np.c_[X, np.ones(X.shape[0])]
    A = X.T @ (X * w.reshape((-1, 1)))
    reg = np.full(X.shape[1], LAMBDA)
    if fit_intercept and not regularize_intercept:
        reg[-1] = 0.0
    A[np.arange(X.shape[1]), np.arange(X.shape[1])] += reg
    return np.linalg.solve(A, X.T @ (w * y))


def _fit(method, fit_intercept, X, y, w, mode, batch=8):
    model = LinearRegression(lambda_=LAMBDA, fit_intercept=fit_intercept,
                             method=method, use_float=False)
    if mode == "fit":
        model.fit(X, y, sample_weight=w)
    else:
        for start in range(0, X.shape[0], batch):
            model.partial_fit(X[start:start+batch], y[start:start+batch],
                              sample_weight=w[start:start+batch])
    return model.coef_


@pytest.mark.parametrize("method", ["chol", "sm"])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("use_sparse", [False, True])
@pytest.mark.parametrize("mode", ["fit", "partial_fit"])
def test_weighted_matches_closed_form(method, fit_intercept, use_sparse, mode):
    X, y, w = _make_data()
    expected = _weighted_ridge(X, y, w, fit_intercept)
    Xin = sparse.csr_matrix(X) if use_sparse else X
    coef = _fit(method, fit_intercept, Xin, y, w, mode)
    np.testing.assert_allclose(coef, expected, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("method", ["chol", "sm"])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("use_sparse", [False, True])
@pytest.mark.parametrize("mode", ["fit", "partial_fit"])
def test_integer_weights_match_repeated_rows(method, fit_intercept, use_sparse, mode):
    X, y, _ = _make_data()
    w = np.random.default_rng(1).integers(1, 4, size=NROWS).astype(float)
    reps = w.astype(int)
    expected = LinearRegression(lambda_=LAMBDA, fit_intercept=fit_intercept,
                                method="chol", use_float=False)\
        .fit(np.repeat(X, reps, axis=0), np.repeat(y, reps)).coef_
    Xin = sparse.csr_matrix(X) if use_sparse else X
    coef = _fit(method, fit_intercept, Xin, y, w, mode)
    np.testing.assert_allclose(coef, expected, rtol=1e-8, atol=1e-10)


def test_weighted_sm_fewer_rows_than_columns():
    ### With fewer rows than columns and dense inputs, method="sm" builds the
    ### inverse directly from lambda*I, which also regularizes the intercept.
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3, 6))
    y = rng.normal(size=3) + 5.0
    w = rng.uniform(0.1, 3.0, size=3)
    expected = _weighted_ridge(X, y, w, True, regularize_intercept=True)
    coef = LinearRegression(lambda_=LAMBDA, method="sm", use_float=False)\
        .fit(X, y, sample_weight=w).coef_
    np.testing.assert_allclose(coef, expected, rtol=1e-8, atol=1e-10)


def test_sparse_sample_weight_wrong_length():
    X, y, w = _make_data()
    with pytest.raises(ValueError):
        LinearRegression().fit(sparse.csr_matrix(X), y, sample_weight=w[:-1])


def test_logistic_ucb_sparse_matches_dense():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    a = rng.integers(2, size=200)
    r = (X @ np.array([1.0, -1.0, 0.5, 0.0]) + rng.normal(size=200) > 0).astype(int)
    preds = []
    for Xin in [X, sparse.csr_matrix(X)]:
        policy = LogisticUCB(nchoices=2, beta_prior=None, random_state=1)
        policy.fit(Xin, a, r)
        preds.append(policy.decision_function(Xin[:20]))
    np.testing.assert_allclose(preds[1], preds[0], rtol=1e-6, atol=1e-8)
