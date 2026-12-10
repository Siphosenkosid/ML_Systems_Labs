
import numpy as np
import pytest

from task1 import preprocess, softmax


def test_valid_image():
    image = np.zeros((28, 28))
    result = preprocess(image)

    assert result.shape == (1, 1, 28, 28)
    assert result.dtype == np.float32


def test_invalid_shape():
    image = np.zeros((10, 10))

    with pytest.raises(ValueError):
        preprocess(image)


def test_invalid_range():
    image = np.full((28, 28), 2.0)

    with pytest.raises(ValueError):
        preprocess(image)


def test_negative_values():
    image = np.full((28, 28), -1.0)

    with pytest.raises(ValueError):
        preprocess(image)


def test_nan_values():
    image = np.full((28, 28), np.nan)

    with pytest.raises(ValueError):
        preprocess(image)


def test_infinite_values():
    image = np.full((28, 28), np.inf)

    with pytest.raises(ValueError):
        preprocess(image)


def test_boundary_values():
    image = np.zeros((28, 28))
    image[0, 0] = 1.0

    result = preprocess(image)

    assert result.min() == 0.0
    assert result.max() == 1.0


def test_softmax():
    logits = np.arange(10, dtype=np.float32)
    probabilities = softmax(logits)

    assert len(probabilities) == 10
    assert np.isclose(probabilities.sum(), 1.0)
    assert np.all(probabilities >= 0)
    assert np.argmax(probabilities) == 9
