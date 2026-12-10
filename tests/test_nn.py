import gzip
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mlfs import nn
from mlfs.nn import MLP, SGD, Adam, load_mnist, mnist_available, softmax_cross_entropy, train


def numerical_grad(model, X, y, param, eps=1e-6):
    g = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = param[i]
        param[i] = old + eps
        lp = model.loss_and_grads(X, y)[0]
        param[i] = old - eps
        lm = model.loss_and_grads(X, y)[0]
        param[i] = old
        g[i] = (lp - lm) / (2 * eps)
    return g


def rel_error(a, b):
    return np.abs(a - b).max() / max(np.abs(a).max() + np.abs(b).max(), 1e-12)


@pytest.fixture
def tiny():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 6))
    y = rng.integers(0, 4, size=12)
    model = MLP([6, 8, 7, 4], seed=2)
    # non-zero biases so that the bias gradients are exercised properly
    for b in model.b:
        b += rng.normal(scale=0.3, size=b.shape)
    return model, X, y


def test_gradient_check_every_layer(tiny):
    model, X, y = tiny
    _, grads = model.loss_and_grads(X, y)
    names = [f"{k}{l + 1}" for l in range(len(model.W)) for k in ("W", "b")]
    assert len(grads) == len(model.params) == 6
    for name, p, g in zip(names, model.params, grads, strict=True):
        err = rel_error(g, numerical_grad(model, X, y, p))
        assert err < 1e-7, f"{name}: relative error {err:.2e}"


def test_softmax_cross_entropy_is_stable_and_correct():
    logits = np.array([[1000.0, 0.0, -1000.0], [0.0, 0.0, 0.0]])
    loss, grad = softmax_cross_entropy(logits, np.array([0, 2]))
    assert np.isfinite(loss) and np.isfinite(grad).all()
    assert loss == pytest.approx((0.0 + np.log(3)) / 2)
    np.testing.assert_allclose(grad.sum(axis=1), 0, atol=1e-12)


def test_he_init_variance():
    m = MLP([400, 300, 10], seed=0)
    assert m.W[0].std() == pytest.approx(np.sqrt(2 / 400), rel=0.03)
    assert not m.b[0].any()


def test_sgd_momentum_carries_the_previous_step():
    params = np.array([3.0, -1.0])
    opt = SGD([params], lr=0.25, momentum=0.5)

    opt.step([np.array([4.0, -8.0])])
    np.testing.assert_allclose(params, [2.0, 1.0])
    opt.step([np.array([0.0, 0.0])])
    np.testing.assert_allclose(params, [1.5, 2.0])


def test_adam_bias_correction_on_two_steps_with_a_sign_change():
    params = np.array([1.0])
    opt = Adam([params], lr=0.1, beta1=0.5, beta2=0.5, eps=0.0)

    opt.step([np.array([2.0])])
    assert params[0] == pytest.approx(0.9)
    opt.step([np.array([-4.0])])
    # The corrected moments at step two are -2 and 12.
    assert params[0] == pytest.approx(0.9 + 0.2 / np.sqrt(12))


def test_adam_epsilon_damps_update_for_a_small_gradient():
    params = np.array([1.0, -1.0])
    opt = Adam([params], lr=0.2, eps=0.5)

    opt.step([np.array([0.5, 0.0])])

    np.testing.assert_allclose(params, [0.9, -1.0])


@pytest.mark.parametrize("optimizer", [SGD, Adam])
def test_optimizer_rejects_missing_gradients(optimizer):
    opt = optimizer([np.array([1.0])])

    with pytest.raises(ValueError):
        opt.step([])


@pytest.mark.parametrize(
    "make_opt",
    [lambda p: SGD(p, lr=0.05, momentum=0.9), lambda p: Adam(p, lr=0.01)],
    ids=["sgd_momentum", "adam"],
)
def test_overfits_tiny_batch(make_opt):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(16, 20)), rng.integers(0, 5, size=16)  # random labels: memorise only
    model = MLP([20, 64, 5], seed=0)
    hist = train(
        model, make_opt(model.params), X, y, X, y, epochs=300, batch_size=16, verbose=False
    )
    assert hist["loss"][-1] < 0.01
    assert hist["train_acc"][-1] == 1.0


def test_minibatch_training_learns_separable_problem():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=600)
    X = rng.normal(size=(600, 5)) + 3 * np.eye(3, 5)[y]
    model = MLP([5, 16, 3], seed=0)
    hist = train(
        model, Adam(model.params, lr=0.01), X, y, X, y, epochs=20, batch_size=32, verbose=False
    )
    assert hist["val_acc"][-1] > 0.95


def test_training_uses_the_seed_and_keeps_the_last_partial_batch():
    X = np.arange(7).reshape(-1, 1)
    y = X[:, 0] % 2
    X_val, y_val = np.array([[8], [9]]), np.array([0, 0])
    model = SimpleNamespace(
        loss_and_grads=Mock(side_effect=lambda x, labels: (x.mean(), [labels])),
        predict=lambda x: x[:, 0] % 2,
    )
    optimizer = SimpleNamespace(step=Mock())

    hist = train(
        model, optimizer, X, y, X_val, y_val, epochs=2, batch_size=3, seed=7, verbose=False
    )

    assert model.loss_and_grads.call_count == optimizer.step.call_count == 6
    rng = np.random.default_rng(7)
    expected_losses = []
    batches = iter(model.loss_and_grads.call_args_list)
    updates = iter(optimizer.step.call_args_list)
    for _ in range(2):
        shuffled = rng.permutation(len(X))
        losses = []
        for batch in np.split(shuffled, [3, 6]):
            features, labels = next(batches).args
            np.testing.assert_array_equal(features, X[batch])
            np.testing.assert_array_equal(labels, y[batch])
            np.testing.assert_array_equal(next(updates).args[0][0], labels)
            losses.append(X[batch].mean())
        expected_losses.append(np.mean(losses))
    assert hist["loss"] == pytest.approx(expected_losses)
    assert hist["train_acc"] == [1.0, 1.0]
    assert hist["val_acc"] == [0.5, 0.5]


def test_idx_decodes_big_endian_dimensions_and_unsigned_pixels(tmp_path):
    path = tmp_path / "images.gz"
    pixels = bytes(range(256)) + bytes(reversed(range(256)))
    path.write_bytes(gzip.compress(struct.pack(">HBBIII", 0, 8, 3, 2, 1, 256) + pixels))

    decoded = nn._read_idx(path)

    assert decoded.dtype == np.uint8
    assert decoded.shape == (2, 1, 256)
    np.testing.assert_array_equal(decoded[:, 0], [range(256), range(255, -1, -1)])


@pytest.mark.parametrize(
    ("dtype_code", "length", "message"),
    [(9, 2, "expected unsigned-byte IDX"), (8, 3, "truncated file")],
)
def test_idx_rejects_non_byte_type_and_short_payload(tmp_path, dtype_code, length, message):
    path = tmp_path / "labels.gz"
    path.write_bytes(gzip.compress(struct.pack(">HBBI", 0, dtype_code, 1, length) + b"\x00\x01"))

    with pytest.raises(ValueError, match=message):
        nn._read_idx(path)


def test_mnist_missing_cache_can_disable_download(tmp_path, monkeypatch):
    retrieve = Mock(side_effect=AssertionError("download must stay disabled"))
    monkeypatch.setattr(nn.urllib.request, "urlretrieve", retrieve)

    with pytest.raises(FileNotFoundError):
        load_mnist(tmp_path, download=False)

    retrieve.assert_not_called()


def test_mnist_fetches_only_missing_files_and_normalizes_images(tmp_path, monkeypatch):
    pixels = np.zeros((28, 28), dtype=np.uint8)
    pixels[0, :3] = [255, 128, 1]
    raw = {
        "train-images-idx3-ubyte.gz": np.broadcast_to(pixels, (60_000, 28, 28)),
        "train-labels-idx1-ubyte.gz": np.broadcast_to(np.uint8(8), (60_000,)),
        "t10k-images-idx3-ubyte.gz": np.broadcast_to(pixels.T, (10_000, 28, 28)),
        "t10k-labels-idx1-ubyte.gz": np.broadcast_to(np.uint8(3), (10_000,)),
    }
    missing = "t10k-labels-idx1-ubyte.gz"
    for name in raw.keys() - {missing}:
        (tmp_path / name).touch()
    monkeypatch.setattr(nn, "_read_idx", lambda path: raw[path.name])
    retrieve = Mock(side_effect=lambda url, path: path.touch())
    monkeypatch.setattr(nn.urllib.request, "urlretrieve", retrieve)

    x_train, y_train, x_test, y_test = load_mnist(tmp_path)

    assert x_train.shape == (60_000, 784) and x_test.shape == (10_000, 784)
    assert x_train.dtype == x_test.dtype == np.float32
    assert y_train.shape == (60_000,) and y_test.shape == (10_000,)
    assert y_train.dtype == y_test.dtype == np.int64
    assert (y_train[0], y_test[-1]) == (8, 3)
    np.testing.assert_allclose(x_train[0, :3], [1.0, 128 / 255, 1 / 255])
    np.testing.assert_allclose(x_test[-1, [0, 28, 56]], [1.0, 128 / 255, 1 / 255])
    retrieve.assert_called_once_with(nn.MNIST_URL + missing, tmp_path / missing)


@pytest.mark.skipif(not mnist_available(), reason="MNIST not cached in data/")
def test_mnist_loads_and_one_epoch_learns():
    x_tr, y_tr, x_te, y_te = load_mnist(download=False)
    assert x_tr.shape == (60000, 784) and x_te.shape == (10000, 784)
    assert 0.0 <= x_tr.min() and x_tr.max() == 1.0
    assert np.bincount(y_tr).min() > 5000
    model = MLP([784, 128, 10], seed=0, dtype=np.float32)
    train(
        model,
        Adam(model.params),
        x_tr[:20000],
        y_tr[:20000],
        x_te[:10],
        y_te[:10],
        epochs=2,
        verbose=False,
    )
    assert (model.predict(x_te) == y_te).mean() > 0.93
