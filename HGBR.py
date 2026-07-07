"""Training script for the friction coefficient model.

Fits a histogram-based gradient boosting regressor (HGBR), estimates its
generalization performance with k-fold cross validation, and saves the
final model fitted on the full dataset.
"""

import os
import zlib

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score

from helpers import load_dataset, save_model

DATA_FILE = "dataset.txt"
MODEL_FILE = "HGBR.pkl"
SEED = 42  # Identification of training settings
K_FOLDS = 5

# CV R2s: [0.99344 0.99244 0.99329 0.99333 0.99306]
# m (mean R2) = 0.99311
# r (std R2)  = 0.00040
# Held-out test20 R2: 0.99371
MODEL_V1 = {
    "learning_rate": 0.05,  # shrinkage per boosting step
    "max_iter": 3000,  # max boosting iterations (early stopping cuts this short)
    "max_leaf_nodes": 255,  # tree capacity per iteration
    "min_samples_leaf": 20,
    "l2_regularization": 0.5,  # leaf-value regularization
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 30,
}

# CV R2s: [0.99474 0.9937  0.99428 0.99448 0.99418]
# m (mean R2) = 0.99428
# r (std R2)  = 0.00038
# Held-out test20 R2: 0.99518
MODEL_V2 = {
    "learning_rate": 0.03,  # shrinkage per boosting step
    "max_iter": 8000,  # max boosting iterations (early stopping cuts this short)
    "max_leaf_nodes": 511,  # tree capacity per iteration
    "min_samples_leaf": 10,
    "l2_regularization": 0.5,  # leaf-value regularization
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 50,
}

# CV R2s: [0.99279 0.99192 0.99252 0.9929  0.99252]
# m (mean R2) = 0.99253
# r (std R2)  = 0.00038
# Held-out test20 R2: 0.99322
# 19.1 MB raw, 3.5 MB zipped
MODEL_V3 = {
    "learning_rate": 0.08,  # bigger steps -> early stopping kicks in sooner
    "max_iter": 3000,  # max boosting iterations (early stopping cuts this short)
    "max_leaf_nodes": 127,  # tree capacity per iteration
    "min_samples_leaf": 20,
    "l2_regularization": 0.5,  # leaf-value regularization
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 30,
}


def build_model(random_state=SEED):
    model_params = MODEL_V3
    model = HistGradientBoostingRegressor(
        learning_rate=model_params["learning_rate"],
        max_iter=model_params["max_iter"],
        max_leaf_nodes=model_params["max_leaf_nodes"],
        min_samples_leaf=model_params["min_samples_leaf"],
        l2_regularization=model_params["l2_regularization"],
        early_stopping=model_params["early_stopping"],
        validation_fraction=model_params["validation_fraction"],
        n_iter_no_change=model_params["n_iter_no_change"],
        random_state=random_state,
    )
    return model

def main():

    X, y = load_dataset(DATA_FILE)
    print("Loaded:", X.shape, y.shape)

    # split 80/20 held-out test set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=SEED,
    )
    print("Train:", X_train.shape, "Test:", X_test.shape)

    # K-fold CV on train80 to estimate hold-out R2 and its spread
    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    fold_r2s = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_train), start=1):
        X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
        X_va, y_va = X_train[va_idx], y_train[va_idx]

        model = build_model(random_state=SEED + fold)
        model.fit(X_tr, y_tr)

        r2 = r2_score(y_va, model.predict(X_va))
        fold_r2s.append(r2)
        print(f"Fold {fold}: R2={r2:.5f} ({model.n_iter_} iterations)")

    fold_r2s = np.array(fold_r2s)

    m = float(fold_r2s.mean())
    r = float(fold_r2s.std(ddof=1))

    print("\nCV R2s:", np.round(fold_r2s, 5))
    print(f"m (mean R2) = {m:.5f}")
    print(f"r (std R2)  = {r:.5f}")

    # -----------------------------
    # Train final model on full train80, sanity-check on test20
    # -----------------------------
    final_model = build_model(random_state=SEED)
    final_model.fit(X_train, y_train)

    y_test_pred = final_model.predict(X_test)
    r2_test = r2_score(y_test, y_test_pred)
    print(f"\nHeld-out test20 R2: {r2_test:.5f}")

    # refit on the full dataset: more training data only helps on new samples
    final_model = build_model(random_state=SEED)
    final_model.fit(X, y)

    save_model(final_model, MODEL_FILE)
    raw_mb = os.path.getsize(MODEL_FILE) / 1e6
    with open(MODEL_FILE, "rb") as f:
        zip_mb = len(zlib.compress(f.read(), 6)) / 1e6
    print(f"Saved: {MODEL_FILE} ({raw_mb:.1f} MB raw, "
          f"~{zip_mb:.1f} MB zipped)")

    print(f"\nExpected R2 on unseen data: {m:.3f} "
          f"(CV spread +- {r:.4f}, held-out check {r2_test:.5f})")


if __name__ == "__main__":
    main()
