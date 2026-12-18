# Tests that ``LinearRegression`` leaves the intercept unregularized regardless
# of the fitting path. All paths should produce the closed-form solution
#   coef = inv(A) X'Wy,   A = X'WX + lambda*D,   D = diag(1,...,1,0)
# and keep inv(A) as the matrix used by LinUCB and LinTS. In particular, this
# should hold for method="sm" with dense inputs having fewer rows than columns,
# where the inverse is built through Sherman-Morrison updates.
import numpy as np
import pytest
from scipy import sparse

from contextualbandits.linreg import LinearRegression
from contextualbandits.online import LinUCB

LAMBDA = 2.0


def _make_data(nrows, ncols, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(nrows, ncols))
    y = X @ rng.normal(size=ncols) + 5.0 + 0.1 * rng.normal(size=nrows)
    w = rng.uniform(0.1, 3.0, size=nrows)
    return X, y, w


def _reference(X, y, w):
    Xa = np.c_[X, np.ones(X.shape[0])]
    if w is None:
        w = np.ones(X.shape[0])
    A = Xa.T @ (Xa * w.reshape((-1, 1)))
    A[np.arange(X.shape[1]), np.arange(X.shape[1])] += LAMBDA
    return np.linalg.solve(A, Xa.T @ (w * y)), np.linalg.inv(A)


def _sym(A):
    return np.triu(A) + np.triu(A, 1).T


def _fit_batches(model, X, y, w, batches, use_sparse):
    start = 0
    for size in batches:
        Xb = X[start:start+size]
        Xb = sparse.csr_matrix(Xb) if use_sparse else Xb
        wb = None if w is None else w[start:start+size]
        model.partial_fit(Xb, y[start:start+size], sample_weight=wb)
        start += size
    return model


@pytest.mark.parametrize("method", ["chol", "sm"])
@pytest.mark.parametrize("use_sparse", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("nrows,ncols", [(3, 8), (8, 8), (30, 5)])
def test_fit_matches_unregularized_intercept(method, use_sparse, weighted, nrows, ncols):
    X, y, w = _make_data(nrows, ncols, seed=nrows + ncols)
    w = w if weighted else None
    coef_ref, inv_ref = _reference(X, y, w)
    Xin = sparse.csr_matrix(X) if use_sparse else X
    model = LinearRegression(lambda_=LAMBDA, method=method, calc_inv=True,
                             use_float=False).fit(Xin, y, sample_weight=w)
    np.testing.assert_allclose(model.coef_, coef_ref, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(_sym(model._invXtX), inv_ref, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("method", ["chol", "sm"])
@pytest.mark.parametrize("use_sparse", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("batches", [[2, 3, 1, 10], [1, 1, 1, 1, 1], [12, 2, 2]])
def test_partial_fit_matches_unregularized_intercept(method, use_sparse, weighted, batches):
    ncols = 6
    X, y, w = _make_data(sum(batches), ncols, seed=len(batches))
    w = w if weighted else None
    model = LinearRegression(lambda_=LAMBDA, method=method, calc_inv=True,
                             use_float=False)
    _fit_batches(model, X, y, w, batches, use_sparse)
    coef_ref, inv_ref = _reference(X, y, w)
    np.testing.assert_allclose(model.coef_, coef_ref, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(_sym(model._invXtX), inv_ref, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("weighted", [False, True])
def test_sm_float32_close_to_chol(weighted):
    X, y, w = _make_data(5, 20, seed=10)
    w = w if weighted else None
    coefs = [
        LinearRegression(lambda_=LAMBDA, method=method, use_float=True)
        .fit(X, y, sample_weight=w).coef_
        for method in ["chol", "sm"]
    ]
    np.testing.assert_allclose(coefs[1], coefs[0], rtol=1e-3, atol=1e-4)


def test_sm_fit_intercept_false_unchanged():
    X, y, _ = _make_data(3, 8, seed=3)
    coef = LinearRegression(lambda_=LAMBDA, fit_intercept=False, method="sm",
                            use_float=False).fit(X, y).coef_
    expected = np.linalg.solve(X.T @ X + LAMBDA * np.eye(8), X.T @ y)
    np.testing.assert_allclose(coef, expected, rtol=1e-8, atol=1e-10)


def test_sm_zero_weights_keeps_finite_inverse():
    ### The unregularized intercept is undefined without data, in which case
    ### the inverse stays at its starting point inv(lambda*I).
    X, y, _ = _make_data(3, 8, seed=4)
    model = LinearRegression(lambda_=LAMBDA, method="sm", use_float=False)\
        .fit(X, y, sample_weight=np.zeros(3))
    np.testing.assert_allclose(model.coef_, np.zeros(9))
    np.testing.assert_allclose(_sym(model._invXtX), np.eye(9) / LAMBDA)


def test_ucb_and_thompson_use_unregularized_inverse():
    X, y, _ = _make_data(4, 10, seed=5)
    coef_ref, inv_ref = _reference(X, y, None)
    Xnew, _, _ = _make_data(7, 10, seed=6)
    Xnew_a = np.c_[Xnew, np.ones(Xnew.shape[0])]
    expected = Xnew_a @ coef_ref + 0.5 * np.sqrt(np.einsum("ij,jk,ik->i", Xnew_a, inv_ref, Xnew_a))

    model = LinearRegression(lambda_=LAMBDA, method="sm", use_float=False).fit(X, y)
    np.testing.assert_allclose(model.predict_ucb(Xnew, 0.5), expected, rtol=1e-8)

    model = LinearRegression(lambda_=LAMBDA, method="sm", precompute_ts=True,
                             precompute_ts_multiplier=0.5, use_float=False).fit(X, y)
    M = model._EigMultiplier
    np.testing.assert_allclose(M.T @ M, 0.5 * inv_ref, rtol=1e-6, atol=1e-10)


def test_switching_method_after_sm_fit():
    X, y, _ = _make_data(10, 6, seed=7)
    model = LinearRegression(lambda_=LAMBDA, method="sm", use_float=False)
    model.fit(X[:3], y[:3])
    model.method = "chol"
    model.partial_fit(X[3:], y[3:])
    coef_ref, _ = _reference(X, y, None)
    np.testing.assert_allclose(model.coef_, coef_ref, rtol=1e-8, atol=1e-10)


def test_linucb_sm_matches_chol_with_small_batches():
    rng = np.random.default_rng(8)
    nchoices, ncols = 3, 12
    X = rng.normal(size=(60, ncols))
    a = rng.integers(nchoices, size=60)
    r = X[:, 0] + 3.0 + 0.1 * rng.normal(size=60)
    preds = []
    for method in ["chol", "sm"]:
        policy = LinUCB(nchoices=nchoices, lambda_=LAMBDA, method=method,
                        use_float=False, random_state=1)
        for start in range(0, 60, 6):
            sl = slice(start, start + 6)
            policy.partial_fit(X[sl], a[sl], r[sl])
        preds.append(policy.decision_function(X[:10]))
    np.testing.assert_allclose(preds[1], preds[0], rtol=1e-8, atol=1e-10)
