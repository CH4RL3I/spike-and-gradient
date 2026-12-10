import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge

from mlfs.regression import Standardizer, fit_closed_form, fit_gd, mse_loss


@pytest.fixture(scope="module")
def data():
    X, y = load_diabetes(return_X_y=True)
    return X, y


def test_ols_matches_sklearn(data):
    X, y = data
    ref = LinearRegression().fit(X, y)
    m = fit_closed_form(X, y)
    np.testing.assert_allclose(m.coef_, ref.coef_, rtol=1e-9, atol=1e-9)
    assert m.intercept_ == pytest.approx(ref.intercept_, abs=1e-8)


@pytest.mark.parametrize("alpha", [0.01, 1.0, 50.0])
def test_ridge_matches_sklearn(data, alpha):
    X, y = data
    ref = Ridge(alpha=alpha).fit(X, y)
    m = fit_closed_form(X, y, alpha=alpha)
    np.testing.assert_allclose(m.coef_, ref.coef_, rtol=1e-9, atol=1e-9)
    assert m.intercept_ == pytest.approx(ref.intercept_, abs=1e-8)


def test_ols_on_unscaled_raw_features(data):
    X, y = data
    X = X * np.linspace(1, 1e3, X.shape[1])  # badly scaled columns
    ref = LinearRegression().fit(X, y)
    np.testing.assert_allclose(fit_closed_form(X, y).coef_, ref.coef_, rtol=1e-7)


def test_standardizer(data):
    Xs = Standardizer().fit_transform(data[0])
    np.testing.assert_allclose(Xs.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(Xs.std(0), 1, atol=1e-12)


def test_standardizer_uses_training_statistics_for_constant_columns():
    scaler = Standardizer()
    X = np.array([[1.0, 7.0], [3.0, 7.0]])
    np.testing.assert_allclose(scaler.fit_transform(X), [[-1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(scaler.transform(np.array([[4.0, 9.0]])), [[2.0, 2.0]])


def test_ridge_shrinks_slope_but_preserves_mean_prediction():
    X = np.array([[1.0], [3.0]])
    y = np.array([5.0, 9.0])

    model = fit_closed_form(X, y, alpha=2.0)

    np.testing.assert_allclose(model.coef_, [1.0])
    assert model.intercept_ == pytest.approx(5.0)
    np.testing.assert_allclose(model.predict(X), [6.0, 8.0])


def test_mse_loss_averages_squared_errors_and_penalizes_only_the_slope():
    X = np.array([[1.0], [3.0]])
    y = np.array([4.0, 6.0])
    w = np.array([2.0])

    # Residuals are 1 and 3. Ridge adds 0.5 * 2**2 before dividing by 2n.
    assert mse_loss(X, y, w, b=3.0) == pytest.approx(2.5)
    assert mse_loss(X, y, w, b=3.0, alpha=0.5) == pytest.approx(3.0)


def test_gd_returns_the_intercept_and_penalized_loss_after_one_update():
    X = np.array([[1.0], [3.0]])
    y = np.array([1.0, 3.0])

    model, history = fit_gd(X, y, lr=0.1, epochs=1, alpha=2.0)

    np.testing.assert_allclose(model.coef_, [0.5])
    assert model.intercept_ == pytest.approx(0.2)
    assert history == pytest.approx([2.5, (0.3**2 + 1.3**2 + 2.0 * 0.5**2) / 4])


def test_gd_applies_an_update_for_each_minibatch():
    X = np.array([[1.0], [1.0]])
    y = np.array([2.0, 2.0])

    model, _ = fit_gd(X, y, lr=0.25, epochs=1, batch_size=1)

    # The first update makes w and b 0.5. The second uses residual -1.
    np.testing.assert_allclose(model.coef_, [0.75])
    assert model.intercept_ == pytest.approx(0.75)


def test_batch_gd_converges_to_closed_form(data):
    X, y = data
    Xs = Standardizer().fit_transform(X)
    ref = fit_closed_form(Xs, y)
    m, hist = fit_gd(Xs, y, lr=0.45, epochs=20000)
    np.testing.assert_allclose(m.coef_, ref.coef_, atol=1e-6)
    assert hist[-1] <= hist[0]


def test_ridge_gd_converges_to_closed_form(data):
    X, y = data
    Xs = Standardizer().fit_transform(X)
    ref = fit_closed_form(Xs, y, alpha=20.0)
    m, _ = fit_gd(Xs, y, lr=0.45, epochs=20000, alpha=20.0)
    np.testing.assert_allclose(m.coef_, ref.coef_, atol=1e-5)


def test_minibatch_gd_reaches_neighbourhood_of_optimum(data):
    X, y = data
    Xs = Standardizer().fit_transform(X)
    ref = fit_closed_form(Xs, y)
    best = mse_loss(Xs, y, ref.coef_, ref.intercept_)
    m, hist = fit_gd(Xs, y, lr=0.02, epochs=300, batch_size=32)
    assert hist[-1] < best * 1.01  # within 1 percent of the optimal loss


def test_divergent_learning_rate_is_detected(data):
    Xs = Standardizer().fit_transform(data[0])
    _, hist = fit_gd(Xs, data[1], lr=5.0, epochs=200)
    assert hist[-1] > hist[0] and len(hist) < 202


def test_gd_stops_at_the_first_finite_but_exploding_loss():
    X, y = np.zeros((2, 1)), np.full(2, 2.0)

    model, history = fit_gd(X, y, lr=1e6, epochs=5)

    np.testing.assert_array_equal(model.coef_, [0.0])
    assert model.intercept_ == pytest.approx(2e6)
    assert history == pytest.approx([2.0, (2e6 - 2) ** 2 / 2])
