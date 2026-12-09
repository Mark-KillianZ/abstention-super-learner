"""Build one row per commune and election E (2007-2022):
target = commune abstention minus national abstention (percentage points),
inputs = previous election (E-5) and the latest census available before E."""
import pandas as pd, numpy as np, pyarrow.parquet as pq
from common import DATA, WORK

e = pd.read_parquet(WORK / "elections_commune.parquet")
nat = e.groupby(["year", "round"]).apply(lambda x: 1 - x.voters.sum() / x.registered.sum()).rename("nat").reset_index()
e = e.merge(nat, on=["year", "round"])
e["dev"] = (e.abst - e.nat) * 100
print("national abstention (metropolitan France + overseas departments):")
print(nat.round(4).to_string(index=False))

c = pq.read_table(DATA / "comparateur.parquet").to_pandas()
c = c[c.GEO_OBJECT == "COM"]
wide = c.pivot_table(index="GEO", columns=["TAB_MEASURE", "TIME_PERIOD"], values="OBS_VALUE", aggfunc="first")


def col(measure, year):
    return wide[(measure, year)] if (measure, year) in wide.columns else pd.Series(np.nan, index=wide.index)


# most recent census published before each election
POP = {2007: "1999", 2012: "2007", 2017: "2012", 2022: "2017"}
POP_PREV = {2007: "1990", 2012: "1999", 2017: "2007", 2022: "2012"}
HOUSING = {2007: "2012", 2012: "2012", 2017: "2012", 2022: "2017"}   # housing series starts in 2012

t1 = e[e["round"] == 1].set_index(["year", "code"])
t2 = e[e["round"] == 2].set_index(["year", "code"])
rows = []
for E in [2007, 2012, 2017, 2022]:
    L = E - 5
    cur = t1.loc[E]
    f = pd.DataFrame(index=cur.index)
    f["year"] = E
    f["y"] = cur.dev
    f["registered"] = cur.registered
    f["lag_dev"] = t1.loc[L].dev.reindex(f.index)
    f["lag_dev_t2"] = t2.loc[L].dev.reindex(f.index)
    f["lag_bn"] = t1.loc[L].blank_invalid.reindex(f.index) * 100
    f["log_registered"] = np.log(cur.registered)
    pop = col("POP", POP[E]).reindex(f.index)
    area = col("SUP", "2023").reindex(f.index).replace(0, np.nan)   # land area does not change
    f["log_density"] = np.log((pop + 1) / area)
    f["pop_growth"] = (pop / col("POP", POP_PREV[E]).reindex(f.index).replace(0, np.nan) - 1) * 100
    f["registered_per_pop"] = cur.registered / pop.replace(0, np.nan)
    y = HOUSING[E]
    dw = col("DWELLINGS", y).reindex(f.index)
    f["sh_secondary"] = col("DWELLINGS_OCS_DW_SEC_DW_OCC", y).reindex(f.index) / dw * 100
    f["sh_vacant"] = col("DWELLINGS_OCS_DW_VAC", y).reindex(f.index) / dw * 100
    f["sh_owner"] = col("DWELLINGS_OCS_DW_MAIN_TSH_100", y).reindex(f.index) / col("DWELLINGS_OCS_DW_MAIN", y).reindex(f.index) * 100
    p = col("POP", y).reindex(f.index)
    f["sh_15_64"] = col("POP_AGE_Y15T64", y).reindex(f.index) / p * 100
    f["jobs_per_pop"] = col("NBEMP_EMPFORM_2", y).reindex(f.index) / p
    f["median_income_2023"] = col("MED_SL", "2023").reindex(f.index)   # descriptive only, never a model input
    f["dom"] = f.index.str.startswith("97").astype(int)
    f["corse"] = (f.index.str.startswith("2A") | f.index.str.startswith("2B")).astype(int)
    f["dep"] = np.where(f.index.str.startswith("97"), f.index.str[:3], f.index.str[:2])
    rows.append(f)
df = pd.concat(rows).reset_index().rename(columns={"index": "code"})
df["dep_lag_dev"] = df.groupby(["year", "dep"]).lag_dev.transform("mean")
df.to_parquet(WORK / "panel.parquet")
print("panel:", df.shape)
