"""Two figures, in French and English: model comparison (2022) and the 1965-2022 trend."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import RESULTS, FIGURES

BLUE, ORANGE, GRAY, DARK, MID = "#257de0", "#f47230", "#b8b8b8", "#191919", "#666666"
plt.rcParams["font.family"] = "DejaVu Sans"
res = json.load(open(RESULTS / "results_2022.json"))
interp = json.load(open(RESULTS / "interpretation_2022.json"))
trend = pd.read_csv(RESULTS / "trend_1965_2022.csv")
r2 = res["r2"]
singles = {k: v for k, v in r2.items() if k not in ("Super Learner", "Persistence (previous deviation)",
                                                     "National average (zero deviation)")}
best = max(singles, key=singles.get)

TXT = {
    "fr": dict(
        bars=[("Sociologie seule\n(données Insee)", interp["r2_census_only_gbm"]),
              ("Historique seul\n(écart de 2017 reconduit)", r2["Persistence (previous deviation)"]),
              (f"Meilleur modèle seul\n({best.lower()})", r2[best]),
              ("Super Learner\n(historique + sociologie)", r2["Super Learner"])],
        title1=f"Prédire l'abstention de {round(res['n_communes'] / 1000)} 000 communes",
        sub1="Présidentielle 2022, 1er tour. Modèles entraînés sur 2007–2017, testés sur 2022.",
        x1="Part des écarts d'abstention entre communes expliquée en 2022 (R²)",
        foot1=f"Communes de 200 inscrits ou plus ({res['share_of_registered'] * 100:.0f} % des électeurs). Cible : écart à l'abstention nationale.\n"
              "Sources : ministère de l'Intérieur via data.gouv.fr, Insee.",
        title2="L'abstention à la présidentielle, 1965–2022",
        sub2="France métropolitaine, part des inscrits n'ayant pas voté.",
        r1="1er tour", r2="2nd tour",
        n69="1969 : 31 %\n(appel du PCF à l'abstention)", n02="2002 : 27 %",
        foot2="Sources : CDSP Sciences Po / ministère de l'Intérieur (1965–2012), data.gouv.fr (2017–2022).",
        pct=lambda v: f"{v:.0f} %".replace(".", ",")),
    "en": dict(
        bars=[("Census data only\n(Insee)", interp["r2_census_only_gbm"]),
              ("History only\n(2017 deviation carried over)", r2["Persistence (previous deviation)"]),
              (f"Best single model\n({best.lower()})", r2[best]),
              ("Super Learner\n(history + census)", r2["Super Learner"])],
        title1=f"Predicting abstention in {round(res['n_communes'] / 1000)},000 French communes",
        sub1="2022 presidential election, first round. Trained on 2007–2017, tested on 2022.",
        x1="Share of between-commune abstention differences explained in 2022 (R²)",
        foot1=f"Communes with 200+ registered voters ({res['share_of_registered']:.0%} of voters). Target: deviation from national abstention.\n"
              "Sources: French Ministry of the Interior via data.gouv.fr, Insee.",
        title2="Abstention in French presidential elections, 1965–2022",
        sub2="Metropolitan France, share of registered voters who did not vote.",
        r1="1st round", r2="2nd round",
        n69="1969: 31%\n(Communist Party called to abstain)", n02="2002: 27%",
        foot2="Sources: CDSP Sciences Po / Ministry of the Interior (1965–2012), data.gouv.fr (2017–2022).",
        pct=lambda v: f"{v:.0f}%"),
}


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MID)
    ax.set_axisbelow(True)


for lang, T in TXT.items():
    # Figure 1: model comparison
    fig, ax = plt.subplots(figsize=(10, 7.2), dpi=150)
    for i, (label, v) in enumerate(T["bars"]):
        c = BLUE if i == len(T["bars"]) - 1 else GRAY
        ax.barh(i, v * 100, height=0.6, color=c, edgecolor="white", linewidth=2)
        ax.text(v * 100 + 0.8, i, T["pct"](v * 100), va="center", fontsize=15,
                color=DARK if c == BLUE else MID, fontweight="bold" if c == BLUE else "normal")
    ax.set_yticks(range(len(T["bars"])))
    ax.set_yticklabels([b[0] for b in T["bars"]], fontsize=13, color=DARK)
    ax.set_xlim(0, 80)
    ax.axvline(0, color=DARK, lw=1.2)
    style(ax)
    ax.tick_params(axis="y", colors=DARK)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#d0d0d0")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#ececec")
    ax.set_xlabel(T["x1"], fontsize=12, color=MID, labelpad=10)
    fig.text(0.02, 0.95, T["title1"], fontsize=19, fontweight="bold", color=DARK)
    fig.text(0.02, 0.905, T["sub1"], fontsize=12, color=MID)
    fig.text(0.02, 0.02, T["foot1"], fontsize=10, color=MID)
    plt.subplots_adjust(left=0.30, right=0.95, top=0.84, bottom=0.17)
    fig.savefig(FIGURES / f"model_comparison_2022_{lang}.png", facecolor="white")
    plt.close(fig)

    # Figure 2: long-run trend
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=150)
    for rnd, c, lab in [(1, BLUE, T["r1"]), (2, ORANGE, T["r2"])]:
        x = trend[trend["round"] == rnd]
        ax.plot(x.year, x.abstention_pct, color=c, lw=2.2, marker="o", ms=8, mec="white", mew=2, label=lab)
        last = x.iloc[-1]
        ax.text(last.year + 0.8, last.abstention_pct + (1.6 if rnd == 2 else -1.6),
                f"{lab} : {T['pct'](last.abstention_pct)}" if lang == "fr" else f"{lab}: {T['pct'](last.abstention_pct)}",
                color=DARK, fontsize=11, va="center")
    p69 = trend[(trend["round"] == 2) & (trend.year == 1969)].iloc[0]
    p02 = trend[(trend["round"] == 1) & (trend.year == 2002)].iloc[0]
    ax.annotate(T["n69"], (p69.year, p69.abstention_pct), xytext=(1972.5, 33.5), fontsize=10.5, color=MID,
                arrowprops=dict(arrowstyle="-", color=MID, lw=0.8))
    ax.annotate(T["n02"], (p02.year, p02.abstention_pct), xytext=(1995.5, 30.5), fontsize=10.5, color=MID,
                arrowprops=dict(arrowstyle="-", color=MID, lw=0.8))
    ax.set_ylim(0, 36)
    ax.set_xlim(1962, 2033)
    ax.set_xticks(sorted(trend.year.unique()))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: T["pct"](v)))
    style(ax)
    ax.spines["left"].set_color("#d0d0d0")
    ax.spines["bottom"].set_color("#d0d0d0")
    ax.grid(axis="y", color="#ececec")
    ax.legend(frameon=False, loc="lower left", fontsize=11)
    fig.text(0.02, 0.95, T["title2"], fontsize=19, fontweight="bold", color=DARK)
    fig.text(0.02, 0.905, T["sub2"], fontsize=12, color=MID)
    fig.text(0.02, 0.02, T["foot2"], fontsize=10, color=MID)
    plt.subplots_adjust(left=0.08, right=0.93, top=0.86, bottom=0.12)
    fig.savefig(FIGURES / f"abstention_trend_1965_2022_{lang}.png", facecolor="white")
    plt.close(fig)
print("figures saved to", FIGURES)
