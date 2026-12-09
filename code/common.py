"""Shared paths, settings and model library."""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"        # raw files, downloaded by hand (see data/README.md)
WORK = ROOT / "work"        # intermediate files (not versioned)
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for p in (WORK, RESULTS, FIGURES):
    p.mkdir(exist_ok=True)

SEED = 0
MIN_REGISTERED = 200        # communes with fewer registered voters are too noisy
TEST_YEAR = 2022

# Model inputs. Only information available before each election:
# electoral history (previous presidential election) and census data
# from the most recent census before the election (see 02_features.py).
FEATURES = [
    "lag_dev", "lag_dev_t2", "lag_bn", "dep_lag_dev",          # electoral history
    "log_registered", "log_density", "pop_growth", "registered_per_pop",
    "sh_secondary", "sh_vacant", "sh_owner", "sh_15_64", "jobs_per_pop",
    "dom", "corse",
]


def load_panel():
    df = pd.read_parquet(WORK / "panel.parquet")
    df = df[df.registered >= MIN_REGISTERED].copy()
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())
    return df


def library():
    """The eight candidate algorithms of the Super Learner."""
    import lightgbm as lgb
    from sklearn.linear_model import LinearRegression, LassoCV, ElasticNetCV
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    return {
        "Persistence (previous deviation)": None,
        "National average (zero deviation)": None,
        "OLS": make_pipeline(StandardScaler(), LinearRegression()),
        "Lasso": make_pipeline(StandardScaler(), LassoCV(cv=5)),
        "Elastic net": make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=0.5, cv=5)),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                                               n_jobs=-1, random_state=SEED),
        "Gradient boosting": lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                                               min_child_samples=30, subsample=0.8, subsample_freq=1,
                                               colsample_bytree=0.8, deterministic=True, force_col_wise=True,
                                               verbose=-1, random_state=SEED),
        "Neural network (MLP)": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3,
                                               early_stopping=True, max_iter=300, random_state=SEED)),
    }


def fit_predict(name, model, train, test):
    if name.startswith("Persistence"):
        return test.lag_dev.values
    if name.startswith("National"):
        return np.zeros(len(test))
    model.fit(train[FEATURES], train.y)
    return model.predict(test[FEATURES])


def super_learner(train, test):
    """Fit the Super Learner on `train` and predict `test`.

    Weights: non-negative least squares on out-of-fold predictions,
    normalised to sum to 1. Folds = one election left out at a time
    (or 5 department blocks when only one election is available).
    Returns (prediction, weights, predictions of each candidate).
    """
    from scipy.optimize import nnls
    from sklearn.model_selection import GroupKFold
    names = list(library())
    years = sorted(train.year.unique())
    if len(years) > 1:
        folds = [(np.where(train.year != y)[0], np.where(train.year == y)[0]) for y in years]
    else:
        folds = list(GroupKFold(5).split(train, groups=train.dep))
    Z = np.zeros((len(train), len(names)))
    for fit_idx, val_idx in folds:
        lib = library()
        for k, n in enumerate(names):
            Z[val_idx, k] = fit_predict(n, lib[n], train.iloc[fit_idx], train.iloc[val_idx])
    w, _ = nnls(Z, train.y.values)
    w = w / w.sum()
    lib = library()
    P = np.column_stack([fit_predict(n, lib[n], train, test) for n in names])
    return P @ w, dict(zip(names, w)), dict(zip(names, P.T))


def r2(y, p):
    y = np.asarray(y)
    return 1 - np.mean((y - p) ** 2) / np.var(y)
