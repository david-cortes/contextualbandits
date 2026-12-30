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
INPUTS = {
    "dataframe": pd.DataFrame,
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

    expected = make_model().fit(X, y, sample_weight=w)
    res = make_model().fit(convert(X), y, sample_weight=w)
    np.testing.assert_allclose(res.coef_, expected.coef_, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(res.predict(convert(X)), expected.predict(X))
    if model != "elasticnet":
        np.testing.assert_allclose(res.predict_ucb(convert(X)), expected.predict_ucb(X))

    expected.partial_fit(X[:15], y[:15], sample_weight=w[:15])
    res.partial_fit(convert(X[:15]), y[:15], sample_weight=w[:15])
    np.testing.assert_allclose(res.coef_, expected.coef_, rtol=1e-8, atol=1e-10)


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
def test_non_csr_input_warns(model):
    X, y, _ = _make_data()
    with pytest.warns(UserWarning, match="only supported in CSR"):
        MODELS[model]().fit(sparse.csc_array(X), y)
