"""Small I/O utilities shared by the training script and model consumers."""

import pickle
from pathlib import Path

import numpy as np


def load_dataset(filepath):
    """Read a comma-separated data file into feature matrix and target vector.

    Expects one header line. Every column except the last is treated as a
    feature; the last column is the regression target.
    """
    data = np.loadtxt(filepath, delimiter=",", skiprows=1)
    X, y = data[:, :-1], data[:, -1]
    return X, y


def save_model(model, filepath):
    """Pickle a fitted estimator to disk."""
    with open(filepath, "wb") as f:
        pickle.dump(model, f)


def load_model(filepath):
    """Unpickle an estimator and make sure it can actually predict.

    Raises FileNotFoundError if the file is missing, and TypeError if the
    unpickled object has no callable predict() method.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"No model file at: {path}")

    with open(path, "rb") as f:
        model = pickle.load(f)

    predict = getattr(model, "predict", None)
    if not callable(predict):
        raise TypeError(f"{type(model).__name__} object cannot predict()")
    return model
