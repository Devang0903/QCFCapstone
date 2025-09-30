import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def ridge_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("ridge", Ridge(alpha=3.0, fit_intercept=True, random_state=42))
    ])

def fit_predict_ridge(Xtr, ytr, Xte):
    mdl = ridge_model()
    mdl.fit(Xtr, ytr)
    return float(mdl.predict(Xte)[0])


