# Snowfall onset at Astana Airport

At 20:00 on 15 December 2025, Astana Airport reported dry weather. Half an hour later it reported falling snow. Boosted trees using observations from the airport and the nearby Saryarka station put the chance of snow at 33%, enough to trigger an alert. Logistic regression using the airport alone put it at 9% and issued no alert.

I tested five models on eight winters of weather reports to see how often they could catch a change like that. You can replay the December forecast and check the scores for the entire final winter with one command. It runs offline with Python 3.12 and the standard library.

```bash
python3.12 tools/verify_results.py --issue 2025-12-15T20:00:00+05:00
```

## The final winter

That December forecast was one of the few onsets the two-station trees caught. It had caught the most onsets within the false-alert budget in the two previous winters. In 2025/26 it raised 40 alerts, and snow followed nine of them. Airport-only logistic regression caught 14 onsets and raised 23 false alerts. The two models caught just two of the same onsets.

![Snowfall onsets at Astana Airport by month in 2025/26. Of 165 dry-to-snow transitions, both models caught 2, airport-only logistic regression alone caught 12, boosted trees using both stations alone caught 7, and both missed 144.](docs/figures/holdout.png)

December had 60 observed onsets. Both models missed 47 of them. A single storm can produce several dry-to-snow transitions, so these counts describe changes between successive airport reports.

| Model | Onsets caught | Onsets missed | False alerts | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Monthly snowfall frequency | 0 | 165 | 0 | 0.029 |
| Logistic regression · airport | 14 | 151 | 23 | 0.202 |
| Boosted trees · airport | 13 | 152 | 25 | 0.209 |
| Logistic regression · airport and city | 13 | 152 | 28 | 0.192 |
| Boosted trees · airport and city | 9 | 156 | 31 | 0.189 |

The alert counts use each model’s fixed threshold. Average precision measures how well the model ranked onsets across thresholds. Airport-only trees ranked them best in this winter. [Full holdout results](astana_winter/results/test.json) · [Paired city-station comparison](astana_winter/results/paired_city_diagnostics.json)

## What counted as an onset

Each case starts with a dry report at the airport (UACC). If the report exactly 30 minutes later records pure falling snow or snow grains, that is an onset. A dry or rain-only endpoint counts as a negative. A missing, ambiguous or mixed-precipitation endpoint is excluded.

Of 7,248 scheduled half-hours in the final winter, 5,203 started with a dry report. Of those, 58 lacked a usable endpoint, leaving **5,145 scored cases and 165 onsets**. The archive tells us when the weather was observed. It cannot tell us exactly when snow began between reports or when a forecaster could have received each input. [Coverage by winter](astana_winter/results/Astana_Winter_Coverage.csv)

## How I ran the comparison

I trained on five winters (2018/19–2022/23), chose alert thresholds on the next two (2023/24–2024/25), then scored the last winter (2025/26). Each winter runs from November through March. On validation, I chose thresholds that caught the most onsets while averaging at most two false alerts per calendar week. I froze the models and thresholds before evaluating the final winter. [Frozen study design](astana_winter/protocol/frozen_design.json) · [Validation results](astana_winter/results/validation.json)

Airport observations came from the Iowa Environmental Mesonet. For the two models that also used Saryarka, the latest city report could be up to three hours old. NOAA Global Hourly supplied the city data for training and validation, and Ogimet supplied it for the final winter. The source manifests document the change and the coverage of each archive. [Airport manifest](astana_winter/data/airport_manifest.json) · [City manifest](astana_winter/data/city_manifest.json)

## Run it yourself

To run the benchmark tests, install the pinned packages in a Python 3.12 environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r astana_winter/requirements.txt
python -m unittest discover -s astana_winter/tests -v
```

The figure is drawn from the archived predictions. To regenerate it, install Matplotlib in the same environment and run `python tools/plot_holdout.py`.

<details>
<summary>Rebuild from the source archives</summary>

Run these commands from the repository root in the same environment. The copy gives the rebuild its own directory. Archive requests need network access, and upstream records can change.

```bash
rebuild=$(mktemp -d)
cp -R astana_winter "$rebuild/"
cd "$rebuild/astana_winter"
python scripts/fetch_airport.py --cache "$rebuild/airport-cache"
python scripts/fetch_city.py --cache "$rebuild/city-cache"
python scripts/features.py
python scripts/model.py fit
python scripts/audit.py
python scripts/model.py test
python scripts/paired_diagnostics.py
python scripts/audit.py --include-test
```

[Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml?network=KZ__ASOS) · [NOAA Global Hourly](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) · [Ogimet SYNOP archive](https://www.ogimet.com/getsynop_help.phtml.en)

</details>
