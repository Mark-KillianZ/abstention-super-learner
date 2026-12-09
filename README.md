# Predicting abstention in French communes with a Super Learner

Which French communes abstain more, or less, than the national average in presidential elections? This project predicts each commune's **deviation from national abstention** in the first round, from its electoral history and public census data, with a Super Learner (an optimal weighted combination of eight algorithms).

Tested on the 2022 election, never seen during training, the model explains **68% of the differences in abstention between about 24,000 communes**, more than any of its candidate algorithms alone.

![Model comparison](figures/model_comparison_2022_en.png)

*Résumé en français plus bas.*

## Key findings

- **Abstention has a memory.** 62% of communes stay on the same side of the national average in all five presidential elections from 2002 to 2022, against 35% if chance decided each time.
- **A commune's past predicts its abstention better than the census indicators used here.** Carrying over the 2017 deviation explains 62% of the differences; about ten Insee indicators alone explain 50%; both together, 68%. This does not mean sociology matters little: past abstention summarises it, along with everything these indicators miss (education, detailed age, local habits).
- **The strongest single predictor is the deviation in the previous second round**, ahead of the previous first round.
- **Average error: 2.4 percentage points** per commune (median 1.9).
- **Orders of magnitude (2022, first round):** abstention was 24% in mainland France excluding Corsica, 37% in Corsica and 53% in the overseas departments. It was 30% in the fifth of communes with the lowest median income and 21% in the richest fifth; 27% where homeowners are fewest and 20% where they are most numerous.

![Abstention has a memory](figures/abstention_memory_map_en.png)

## Why the deviation, not the national level?

National abstention depends on the campaign and the moment: no structural variable predicts it, and polls do that job. The deviation between communes is stable from one election to the next. The two combine: national level estimated by polls + predicted deviation = expected abstention in each commune.

## Data

All sources are public. Download instructions are in [`data/README.md`](data/README.md).

- **Turnout by polling station**, presidential elections 2002 to 2022 (French Ministry of the Interior, via data.gouv.fr), aggregated by commune.
- **A single municipal map:** every former commune is assigned to its 2026 commune with Insee's Official Geographic Code (mergers, new communes, districts of Paris, Lyon and Marseille). More than 99.9% of registered voters in mainland France and the overseas departments are matched. French voters abroad and overseas collectivities are excluded: they belong to no commune and have no Insee data.
- **Census indicators** (Insee, *Base du comparateur de territoires*): density, population growth, shares of homeowners, second homes and vacant dwellings, share of people aged 15–64, jobs per inhabitant.
- **Electoral history:** the commune's deviation at the previous presidential election (first and second rounds), its blank and invalid votes, and its department's average deviation.
- **Long-run trend 1965–2022:** CDSP Sciences Po archives, for the context figure only.

Sample: communes with at least 200 registered voters, about 24,000 communes and 97% of voters. Below that size, a single abstainer moves the rate by more than half a point, and the model would learn noise.

## Method

1. One observation = one commune at one election E (2007, 2012, 2017, 2022). Inputs come from election E − 5 and from the latest census published before E.
2. **Eight candidates:** two naive baselines (previous deviation carried over, national average), OLS, lasso, elastic net, random forest, gradient boosting (LightGBM) and a neural network (MLP).
3. **Super Learner weights:** non-negative least squares on out-of-sample predictions, normalised to sum to 1. Out-of-sample predictions are obtained by leaving one whole election out at a time, so that communes from the same election are never split between fitting and validation.
4. **Test:** trained on 2007–2017, tested on 2022.

In 2022 the weights were: OLS 40%, neural network 24%, random forest 18%, persistence 10%, gradient boosting 9%. Weights do not measure individual importance: a model that is weaker on its own can get a large weight when its errors differ from the others', so that they partly cancel out in the combination.

## Robustness

The same protocol, applied to each election using only earlier elections for training:

| Test election | Training | Super Learner | Best single model | Persistence |
|---|---|---|---|---|
| 2022 | 2007–2017 | 68.4% | 67.3% | 62.3% |
| 2017 | 2007–2012 | 69.8% | 67.0% | 65.6% |
| 2012 | 2007 only | 48.6% | 50.4% | 49.4% |

With a single training election (2012 test), the models learn the specifics of 2007 rather than the lasting structure, and simple persistence does as well. The Super Learner pulls ahead from two training elections onwards.

## Limitations

- **Ecological fallacy:** the results describe communes, not individuals. "Poorer communes abstain more" does not show that poorer people abstain more.
- **Association, not causation:** homeowner communes abstain less, but homeowners are also older, and age may be the real driver.
- **Census timing:** the housing series of the census base starts in 2012, so the 2007 and 2012 rows use 2012 housing data. The 2017 and 2022 test elections only use data published before the vote. Median income (2023) is used for description only, never as a model input.
- **Few elections:** only three training elections, so the weights are unstable.
- **Missing variables:** education, detailed age and unemployment, known drivers of abstention, are not in the base used here.

## Reproduce

```bash
pip install -r requirements.txt
# download the six files listed in data/README.md into data/
python code/run_all.py
```

The full run takes about 15 minutes on a laptop. Results go to `results/`, figures to `figures/`.

| Script | Step |
|---|---|
| `01_build_communes.py` | Aggregate polling stations to 2026 communes |
| `02_features.py` | Target and inputs for each commune and election |
| `03_super_learner.py` | Main result: train 2007–2017, test 2022 |
| `04_robustness.py` | Same protocol on 2012, 2017 and 2022 |
| `05_interpretation.py` | Census-only model, permutation importance, orders of magnitude |
| `06_trend.py` | Abstention 1965–2022 |
| `07_figures.py` | Figures in French and English |
| `08_map.py` | Map of abstention memory, 2002–2022 |

Code written with the help of an AI assistant.

## Résumé en français

Sur les cinq présidentielles de 2002 à 2022, 62 % des communes restent du même côté de la moyenne nationale d'abstention, contre 35 % si le hasard décidait : l'abstention a une mémoire. Ce projet prédit l'écart d'abstention de chaque commune à la moyenne nationale au premier tour de la présidentielle, à partir de son histoire électorale et de données publiques de l'Insee, avec un Super Learner (une combinaison pondérée de huit algorithmes). Testé sur 2022, il explique 68 % des écarts entre environ 24 000 communes, contre 62 % pour l'écart de 2017 reconduit tel quel et 50 % pour les seules données de l'Insee : l'histoire électorale d'une commune prédit mieux son abstention que les indicateurs de l'Insee utilisés ici, parce qu'elle résume aussi ce qu'ils ne mesurent pas (diplôme, âge détaillé, habitudes locales). Les résultats décrivent des communes, pas des individus, et des associations, pas des causes.

## Author

Mark-Killian Zinenberg. Licence: MIT.
