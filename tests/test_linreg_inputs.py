# Tests that the linear models give the same results for all the supported
# types of 'X' (arrays, data frames, sparse matrices) as for a NumPy array.
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from contextualbandits.linreg import ElasticNet, LinearRegression

MODELS = {
    "chol": lambda: LinearRegression(method="chol", calc_inv=True, use_float=False),
    "sm": lambda: LinearRegression(method="sm", use_float=False),
    "elasticnet": lambda: ElasticNet(use_float=False),
}


def _to_polars(X):
    pl = pytest.importorskip("polars")
    return pl.DataFrame(X, schema=[f"x{i}" for i in range(X.shape[1])])


INPUTS = {
    "dataframe": pd.DataFrame,
    "sparse_dataframe": lambda X: pd.DataFrame(X).astype(pd.SparseDtype(float, 0.)),
    "sparse_dataframe_nan_fill": lambda X: pd.DataFrame(X).astype(pd.SparseDtype(float, np.nan)),
    "polars": _to_polars,
    "csr": sparse.csr_array,
    "csc": sparse.csc_array,
    "csc_matrix": sparse.csc_matrix,
}


def _make_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 5))
    X[X < -0.5] = 0.
    y = X @ np.arange(5) + 1. + 0.1 * rng.normal(size=40)
    w = rng.uniform(0.5, 2., size=40)
    return X, y, w


@pytest.mark.filterwarnings("ignore:Sparse matrices only supported in CSR")
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("input_type", INPUTS)
def test_input_types_match_numpy(model, input_type):
    X, y, w = _make_data()
    make_model, convert = MODELS[model], INPUTS[input_type]

    expected = make_model().fit(X[:25], y[:25], sample_weight=w[:25])
    res = make_model().fit(convert(X[:25]), y[:25], sample_weight=w[:25])
    np.testing.assert_allclose(res.coef_, expected.coef_, rtol=1e-8, atol=1e-10)

    expected.partial_fit(X[25:], y[25:], sample_weight=w[25:])
    res.partial_fit(convert(X[25:]), y[25:], sample_weight=w[25:])
    np.testing.assert_allclose(res.coef_, expected.coef_, rtol=1e-8, atol=1e-10)

    np.testing.assert_allclose(res.predict(convert(X)), expected.predict(X))
    if model != "elasticnet":
        np.testing.assert_allclose(res.predict_ucb(convert(X)), expected.predict_ucb(X))


@pytest.mark.filterwarnings("ignore:Sparse matrices only supported in CSR")
@pytest.mark.parametrize("method", ["chol", "sm"])
@pytest.mark.parametrize("sample_unique", [False, True])
@pytest.mark.parametrize("input_type", INPUTS)
def test_thompson_matches_numpy(method, sample_unique, input_type):
    X, y, _ = _make_data()
    model = LinearRegression(method=method, precompute_ts=True, use_float=False).fit(X, y)
    expected = model.predict_thompson(X, sample_unique=sample_unique,
                                      random_state=np.random.default_rng(1))
    res = model.predict_thompson(INPUTS[input_type](X), sample_unique=sample_unique,
                                 random_state=np.random.default_rng(1))
    np.testing.assert_allclose(res, expected)


@pytest.mark.parametrize("model", MODELS)
def test_dataframe_with_mixed_dtypes(model):
    X, y, _ = _make_data()
    df = pd.DataFrame(X).add_prefix("x")
    df["x0"] = np.arange(40) % 3
    df["x1"] = df["x1"] > 0
    expected = MODELS[model]().fit(df.to_numpy(dtype=np.float64), y)
    res = MODELS[model]().fit(df, y)
    np.testing.assert_allclose(res.coef_, expected.coef_, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("model", MODELS)
def test_sparse_dataframe_with_mixed_dtypes(model):
    X, y, _ = _make_data()
    df = pd.DataFrame({
        "a": pd.arrays.SparseArray(X[:, 0] > 0, fill_value=False),
        "b": pd.arrays.SparseArray(np.arange(40) % 3, fill_value=0),
        "c": pd.arrays.SparseArray(X[:, 2], fill_value=0.),
    })
    dense = np.c_[X[:, 0] > 0, np.arange(40) % 3, X[:, 2]]
    expected = MODELS[model]().fit(dense, y)
    res = MODELS[model]().fit(df, y)
    np.testing.assert_allclose(res.coef_, expected.coef_, rtol=1e-8, atol=1e-10)


@pytest.mark.filterwarnings("ignore:Sparse matrices only supported in CSR")
@pytest.mark.parametrize("input_type", INPUTS)
def test_unfit_ucb_matches_numpy(input_type):
    X, _, _ = _make_data()
    expected = LinearRegression(calc_inv=True, use_float=False).predict_ucb(X)
    res = LinearRegression(calc_inv=True, use_float=False)\
        .predict_ucb(INPUTS[input_type](X))
    np.testing.assert_allclose(res, expected)


@pytest.mark.parametrize("model", MODELS)
def test_non_csr_input_warns(model):
    X, y, _ = _make_data()
    with pytest.warns(UserWarning, match="only supported in CSR"):
        MODELS[model]().fit(sparse.csc_array(X), y)


@pytest.mark.parametrize("model", MODELS)
def test_sparse_dataframe_is_not_densified(model, monkeypatch):
    X, y, _ = _make_data()
    df = INPUTS["sparse_dataframe"](X)

    def fail(*args, **kwargs):
        raise AssertionError("Sparse data frame was densified.")

    monkeypatch.setattr(pd.DataFrame, "to_numpy", fail)
    MODELS[model]().fit(df, y).partial_fit(df, y).predict(df)
