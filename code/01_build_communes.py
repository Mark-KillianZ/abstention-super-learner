"""Aggregate presidential results (2002-2022) from polling stations to communes,
on the 2026 municipal map (mergers and new communes followed with the
Insee Official Geographic Code)."""
import pandas as pd, pyarrow.parquet as pq
from common import DATA, WORK

communes = pd.read_csv(DATA / "v_commune_2026.csv", dtype=str)
current = set(communes.loc[communes.TYPECOM == "COM", "COM"])

# old code -> new code
mapping = {}
# delegated / associated communes and municipal districts point to their parent
for _, r in communes[communes.TYPECOM.isin(["COMD", "COMA", "ARM"])].iterrows():
    if isinstance(r.COMPARENT, str) and r.COM != r.COMPARENT:
        mapping.setdefault(r.COM, r.COMPARENT)
# mergers and code changes, oldest first so the latest event wins
moves = pd.read_csv(DATA / "v_mvt_commune_2026.csv", dtype=str).sort_values("DATE_EFF")
moves = moves[~moves.MOD.isin(["10", "20", "21", "30"])          # renames, creations, splits
              & (moves.TYPECOM_AP == "COM") & (moves.COM_AV != moves.COM_AP)]
for _, r in moves.iterrows():
    mapping[r.COM_AV] = r.COM_AP
# Paris, Lyon and Marseille districts
mapping.update({f"751{i:02d}": "75056" for i in range(1, 21)})
mapping.update({f"6938{i}": "69123" for i in range(1, 10)})
mapping.update({f"132{i:02d}": "13055" for i in range(1, 17)})


def to_2026(code):
    for _ in range(15):
        if code in current or code not in mapping:
            break
        code = mapping[code]
    return code


res = pq.read_table(DATA / "general_results.parquet").to_pandas()
res = res[res.id_election.str.contains("_pres_")].copy()
res["year"] = res.id_election.str[:4].astype(int)
res["round"] = res.id_election.str[-1].astype(int)
res["code"] = res.code_commune.astype(str).map(to_2026)
agg = (res.groupby(["year", "round", "code"], as_index=False)
          [["inscrits", "votants", "blancs", "nuls", "exprimes"]].sum()
          .rename(columns={"inscrits": "registered", "votants": "voters", "blancs": "blank",
                           "nuls": "invalid", "exprimes": "valid"}))
agg["matched"] = agg.code.isin(current)
check = agg.groupby(["year", "round"]).apply(
    lambda x: x.registered[x.matched].sum() / x.registered.sum()).rename("share_of_registered_matched")
print(check.round(4).to_string())
# unmatched = French voters abroad and overseas collectivities (no commune, no Insee data)
agg = agg[agg.matched].drop(columns="matched")
agg["abst"] = 1 - agg.voters / agg.registered
agg["blank_invalid"] = (agg.blank + agg.invalid) / agg.voters
agg.to_parquet(WORK / "elections_commune.parquet")
print("saved", len(agg), "commune-election rows")
