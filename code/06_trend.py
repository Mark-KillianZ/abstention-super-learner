"""Turnout trend 1965-2022, metropolitan France (CDSP archives + aggregated results)."""
import glob, re, zipfile
import pandas as pd
from common import DATA, WORK, RESULTS

zipfile.ZipFile(DATA / "PRESIDENTIELLES_1965-2012-csv.zip").extractall(WORK / "cdsp")
rows = []
for f in sorted(glob.glob(str(WORK / "cdsp" / "*" / "cdsp_presi*_circ.csv"))):
    year, rnd = re.search(r"presi(\d{4})t(\d)", f).groups()
    if int(year) >= 2017:
        continue
    for enc in ["utf-8", "latin-1"]:
        try:
            d = pd.read_csv(f, dtype={0: str}, encoding=enc)
            break
        except UnicodeDecodeError:
            pass
    dep = d.iloc[:, 0].astype(str).str.strip()
    d = d[~dep.str.match(r"^(9[7-9]|Z)")]          # metropolitan France only
    rows.append((int(year), int(rnd), d["Inscrits"].sum(), d["Votants"].sum()))
e = pd.read_parquet(WORK / "elections_commune.parquet")
e = e[~e.code.str.startswith("97")]
for (y, r), x in e.groupby(["year", "round"]):
    if y >= 2017:
        rows.append((y, r, x.registered.sum(), x.voters.sum()))
t = pd.DataFrame(rows, columns=["year", "round", "registered", "voters"]).sort_values(["round", "year"])
t["abstention_pct"] = (1 - t.voters / t.registered) * 100
t.to_csv(RESULTS / "trend_1965_2022.csv", index=False)
print(t.round(2).to_string(index=False))
