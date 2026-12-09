"""What the model relies on, and descriptive orders of magnitude for 2022."""
import json, warnings
import numpy as np, pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from common import load_panel, library, fit_predict, r2, FEATURES, RESULTS, WORK, TEST_YEAR
warnings.filterwarnings("ignore")

df = load_panel()
train, test = df[df.year < TEST_YEAR], df[df.year == TEST_YEAR]
out = {}

# 1. census variables only, no electoral history
history = ["lag_dev", "lag_dev_t2", "lag_bn", "dep_lag_dev"]
census = [c for c in FEATURES if c not in history]
gbm = library()["Gradient boosting"]
gbm.fit(train[census], train.y)
out["r2_census_only_gbm"] = r2(test.y, gbm.predict(test[census]))

# 2. permutation importance (gradient boosting, all inputs)
gbm = library()["Gradient boosting"].fit(train[FEATURES], train.y)
pi = permutation_importance(gbm, test[FEATURES], test.y, n_repeats=5, random_state=0, scoring="neg_mean_squared_error")
out["permutation_importance"] = dict(sorted(zip(FEATURES, pi.importances_mean.round(3)), key=lambda kv: -kv[1]))

# 3. descriptive: abstention by group and quintile, 2022 first round
e = pd.read_parquet(WORK / "elections_commune.parquet").query("year == @TEST_YEAR and round == 1").set_index("code")
t = test.join(e[["voters"]], on="code")
rate = lambda g: round((1 - g.voters.sum() / g.registered.sum()) * 100, 1)
t["zone"] = np.where(t.dom == 1, "Overseas departments", np.where(t.corse == 1, "Corsica", "Mainland excl. Corsica"))
out["abstention_by_zone"] = t.groupby("zone").apply(rate).to_dict()
quint = {}
for v in ["sh_owner", "median_income_2023", "sh_vacant", "log_density", "registered"]:
    q = pd.qcut(t[v].rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    quint[v] = t.groupby(q).apply(rate).to_dict()
out["abstention_by_quintile"] = quint

# 4. partial associations, mainland 2022 (points of deviation)
m = t[t.dom == 0].dropna(subset=["median_income_2023"])
X = pd.DataFrame({"owners_+10pts": m.sh_owner / 10, "income_+1000eur": m.median_income_2023 / 1000,
                  "vacant_+1pt": m.sh_vacant, "density_x10": m.log_density / np.log(10), "corsica": m.corse})
ok = X.replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
ols = LinearRegression().fit(X[ok], m.y[ok])
out["partial_associations_mainland_2022"] = dict(zip(X.columns, ols.coef_.round(2)))

json.dump(out, open(RESULTS / "interpretation_2022.json", "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
