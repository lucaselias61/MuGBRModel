# Predicting Brake Friction (μ) with Histogram Gradient Boosting

Data-driven prediction of the friction coefficient (μ) in a truck disc brake, using gradient boosting regression on dynamometer measurements.

## Purpose

The coefficient of friction between brake pad and disc directly determines braking force, and with it the performance and safety of the braking system. This project trains a supervised regression model that predicts the friction coefficient purely from measured operating conditions. No physical friction model.

## Dataset

The data comes from a truck brake dynamometer performing stop-braking maneuvers under systematically varied brake pressures: a rotating disc is brought from a defined initial speed to standstill while the pad is pressed against it. Sensor signals are recorded throughout each stop, alongside the resulting coefficient of friction.

`dataset.txt` is a comma-separated file with a header row and 227,978 samples:

Features:

- `rotor_speed_rpm`
- `brake_pressure_bar`
- `normal_force_kN`
- `pad_temperature_C`
- `rotor_temperature_C`

Target:

- `friction_coefficient`

The rows are shuffled, so no temporal correlations are present and no measurement sequence can be inferred.

## Model

A `HistGradientBoostingRegressor` (scikit-learn): an ensemble of approximatly 1,300 shallow decision trees built sequentially, each tree correcting the errors of the previous ones. The five raw features are used directly — tree ensembles are insensitive to feature scale, so no preprocessing is needed.

Hyperparameters:

- learning rate 0.08
- max 127 leaf nodes per tree, min 20 samples per leaf
- L2 regularization 0.5
- early stopping on an internal 10% validation split (caps the ensemble at ~1,300 of max 3,000 iterations)

### Results

- 5-fold cross validation: **R² = 0.9925 ± 0.0004**
- Separate 20% held-out split: **R² = 0.9932**
- Serialized model size: ~19 MB

## Usage

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python HGBR.py
```

The script loads the dataset, runs 5-fold cross validation for an unbiased performance estimate, sanity-checks on a held-out 20% split, refits on all data, and saves the final model to `HGBR.pkl`.

To use the trained model:

```python
from helpers import load_model, load_dataset

model = load_model("HGBR.pkl")
X, y = load_dataset("dataset.txt")
y_pred = model.predict(X)   # shape (n,)
```

## Requirements

- Python 3.13
- scikit-learn 1.7.0
- NumPy 2.3.1 
