"""Same protocol on each election, using only earlier elections for training."""
import warnings
import pandas as pd
from common import load_panel, super_learner, r2, RESULTS
warnings.filterwarnings("ignore")

df = load_panel()
rows = []
for T in [2012, 2017, 2022]:
    train, test = df[df.year < T], df[df.year == T]
    pred, w, singles = super_learner(train, test)
    learners = {n: r2(test.y, p) for n, p in singles.items() if not n.startswith(("Persistence", "National"))}
    best = max(learners, key=learners.get)
    rows.append({"test_election": T, "training": f"{train.year.min()}-{train.year.max()}",
                 "super_learner_r2": r2(test.y, pred), "best_single_r2": learners[best], "best_single": best,
                 "persistence_r2": r2(test.y, singles["Persistence (previous deviation)"])})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "robustness.csv", index=False)
print(out.round(3).to_string(index=False))
