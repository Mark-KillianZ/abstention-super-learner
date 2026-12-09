"""Main result: train on 2007-2017, test on 2022 (never seen)."""
import json, warnings
import numpy as np, pandas as pd
from common import load_panel, super_learner, r2, RESULTS, WORK, TEST_YEAR
warnings.filterwarnings("ignore")

df = load_panel()
train, test = df[df.year < TEST_YEAR], df[df.year == TEST_YEAR]
pred, weights, singles = super_learner(train, test)
y = test.y.values
scores = {n: r2(y, p) for n, p in singles.items()}
scores["Super Learner"] = r2(y, pred)
mae = float(np.mean(np.abs(y - pred)))
out = {"test_year": TEST_YEAR, "n_communes": int(len(test)),
       "share_of_registered": float(test.registered.sum() / pd.read_parquet(WORK / "panel.parquet")
                                    .query("year == @TEST_YEAR").registered.sum()),
       "r2": scores, "mae_points": mae, "median_abs_error_points": float(np.median(np.abs(y - pred))),
       "weights": weights}
json.dump(out, open(RESULTS / "results_2022.json", "w"), indent=2)
for n, s in sorted(scores.items(), key=lambda kv: -kv[1]):
    print(f"{n:38s} R2 = {s:.3f}")
print(f"MAE = {mae:.2f} points | weights:", {k: round(v, 3) for k, v in weights.items() if v > 0})
