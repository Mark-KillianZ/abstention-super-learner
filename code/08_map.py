"""Map: in how many of the five presidential elections (2002-2022) each commune
abstained more than the national average (first round), with a random baseline."""
import json
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import DATA, WORK, RESULTS, FIGURES

e = pd.read_parquet(WORK / "elections_commune.parquet").query("round == 1")
nat = e.groupby("year").apply(lambda x: 1 - x.voters.sum() / x.registered.sum())
e["above"] = (e.abst > e.year.map(nat)).astype(int)
above = e.pivot(index="code", columns="year", values="above").dropna()
count = above.sum(axis=1).astype(int)
same_side = float(((count == 0) | (count == 5)).mean())

# baseline: shuffle each election independently across communes (keeps each year's share above average)
rng = np.random.default_rng(0)
base = []
for _ in range(200):
    s = sum(rng.permutation(above[c].to_numpy()) for c in above.columns)
    base.append(((s == 0) | (s == 5)).mean())
baseline = float(np.mean(base))
json.dump({"communes": int(len(count)), "same_side_all_five": same_side, "random_baseline": baseline,
           "distribution": {int(k): int(v) for k, v in count.value_counts().sort_index().items()}},
          open(RESULTS / "memory_2002_2022.json", "w"), indent=2)
print(f"same side at all five elections: {same_side:.1%} (random baseline {baseline:.1%})")

# geometries (older municipal map) -> 2026 communes, same rules as 01_build_communes.py
communes = pd.read_csv(DATA / "v_commune_2026.csv", dtype=str)
current = set(communes.loc[communes.TYPECOM == "COM", "COM"])
mapping = {}
for _, r in communes[communes.TYPECOM.isin(["COMD", "COMA", "ARM"])].iterrows():
    if isinstance(r.COMPARENT, str) and r.COM != r.COMPARENT:
        mapping.setdefault(r.COM, r.COMPARENT)
moves = pd.read_csv(DATA / "v_mvt_commune_2026.csv", dtype=str).sort_values("DATE_EFF")
moves = moves[~moves.MOD.isin(["10", "20", "21", "30"]) & (moves.TYPECOM_AP == "COM") & (moves.COM_AV != moves.COM_AP)]
for _, r in moves.iterrows():
    mapping[r.COM_AV] = r.COM_AP


def to_2026(code):
    for _ in range(15):
        if code in current or code not in mapping:
            break
        code = mapping[code]
    return code


g = gpd.read_file(DATA / "communes-version-simplifiee.geojson")
g["n"] = g.code.map(to_2026).map(count)
g = g.to_crs(2154)

COLORS = {0: "#1757ac", 1: "#519ced", 2: "#b6d5f8", 3: "#f6b7b7", 4: "#ec6f6f", 5: "#c62f30"}
TXT = {
    "fr": dict(title="L'abstention a une mémoire",
               sub="Nombre de présidentielles, sur les cinq de 2002 à 2022, où la commune s'est davantage abstenue\nque la moyenne nationale au 1er tour",
               legend="Élections au-dessus de la moyenne", l0="0 : jamais (toujours en dessous)", l5="5 : à chaque fois",
               stat=f"{same_side * 100:.0f} % des communes sont du même côté de la moyenne aux cinq élections, contre {baseline * 100:.0f} % si le hasard décidait à chaque élection.",
               src="France métropolitaine, communes de 2026. Sources : ministère de l'Intérieur via data.gouv.fr, Insee, contours france-geojson. Mark-Killian Zinenberg"),
    "en": dict(title="Abstention has a memory",
               sub="Number of presidential elections, out of five from 2002 to 2022, in which the commune abstained more\nthan the national average in the first round",
               legend="Elections above the average", l0="0: never (always below)", l5="5: every time",
               stat=f"{same_side * 100:.0f}% of communes stay on the same side of the average in all five elections, vs {baseline * 100:.0f}% if chance decided each time.",
               src="Metropolitan France, 2026 communes. Sources: Ministry of the Interior via data.gouv.fr, Insee, france-geojson boundaries. Mark-Killian Zinenberg"),
}
for lang, T in TXT.items():
    fig, ax = plt.subplots(figsize=(10, 11), dpi=200)
    fig.patch.set_facecolor("white")
    g[g.n.isna()].plot(ax=ax, color="#e6e6e6", linewidth=0)
    for k, c in COLORS.items():
        g[g.n == k].plot(ax=ax, color=c, linewidth=0)
    ax.set_axis_off()
    labels = {0: T["l0"], 1: "1", 2: "2", 3: "3", 4: "4", 5: T["l5"]}
    ax.legend(handles=[Patch(color=COLORS[k], label=labels[k]) for k in range(6)], loc="upper right", frameon=False,
              fontsize=11, title=T["legend"], title_fontsize=11, alignment="left", bbox_to_anchor=(1.0, 1.0))
    fig.text(0.05, 0.955, T["title"], fontsize=24, fontweight="bold", color="#191919", family="DejaVu Serif")
    fig.text(0.05, 0.925, T["sub"], fontsize=11.5, color="#555555", va="top")
    fig.text(0.05, 0.035, T["stat"], fontsize=11, color="#191919")
    fig.text(0.05, 0.015, T["src"], fontsize=8.5, color="#555555")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.06)
    fig.savefig(FIGURES / f"abstention_memory_map_{lang}.png", facecolor="white")
    plt.close(fig)
print("maps saved")
