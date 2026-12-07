# Snowfall onset at Astana Airport

Can a nearby weather station help predict whether Astana Airport will report falling snow in 30 minutes? I compared five models across eight winters. The city-augmented boosted trees led on validation. In the final winter, adding city observations reduced the number of onsets caught and increased false alerts for both model families.

At 20:00 on 15 December 2025, the airport reported dry weather. The 20:30 report recorded falling snow. Both boosted models would have alerted. The airport-only score was 28.65% and the two-station score was 33.43%, above their respective cutoffs of 27.63% and 27.72%. Both logistic models stayed below their cutoffs.

Inspect that forecast and recompute the final-winter metrics from the saved predictions with Python 3.12 and the standard library.

```bash
python3.12 tools/verify_results.py --issue 2025-12-15T20:00:00+05:00
```

## The final winter

On the 2025/26 holdout, adding the city station changed boosted trees from **13 to 9** onsets caught and **25 to 31** false alerts. For logistic regression, it changed **14 to 13** onsets caught and **23 to 28** false alerts. Airport-only logistic regression caught **14 of 165** onsets. Of its **37** alerts, **14** were followed by a snow report.

![Snowfall onsets at Astana Airport by month in 2025/26. Of 165 dry-to-snow transitions, both models caught 2, airport-only logistic regression alone caught 12, boosted trees using both stations alone caught 7, and both missed 144.](docs/figures/holdout.png)

December had 60 observed onsets. Both models missed 47 of them. A single storm can produce several dry-to-snow transitions, so these counts describe changes between successive airport reports.

| Model | Onsets caught | Onsets missed | False alerts | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Monthly snowfall frequency | 0 | 165 | 0 | 0.029 |
| Logistic regression · airport | 14 | 151 | 23 | 0.202 |
| Boosted trees · airport | 13 | 152 | 25 | 0.209 |
| Logistic regression · airport and city | 13 | 152 | 28 | 0.192 |
| Boosted trees · airport and city | 9 | 156 | 31 | 0.189 |

The alert counts use each model’s validation threshold. Average precision measures how well the model ranked onsets across thresholds. Airport-only trees ranked them best in this winter. [Full holdout results](astana_winter/results/test.json) · [Paired city-station comparison within each model family](astana_winter/results/paired_city_diagnostics.json)

## What counted as an onset

Each case starts with a dry report at the airport (UACC). If the report exactly 30 minutes later records pure falling snow or snow grains, that is an onset. A dry or rain-only endpoint counts as a negative. A missing, ambiguous or mixed-precipitation endpoint is excluded.

Of 7,248 scheduled half-hours in the final winter, 5,203 started with a dry report. Of those, 58 lacked a usable endpoint, leaving **5,145 scored cases and 165 onsets**. This is a retrospective evaluation using observation timestamps. The onset time is known only to the interval between reports, and forecast lead time in a live service would depend on when the reports arrive. [Coverage by winter](astana_winter/results/Astana_Winter_Coverage.csv)

## How I ran the comparison

I trained on five winters (2018/19–2022/23), chose alert thresholds on the next two (2023/24–2024/25), then scored the last winter (2025/26). Each winter runs from November through March. On validation, I chose thresholds that caught the most onsets while averaging at most two false alerts per calendar week. I froze the models and thresholds before evaluating the final winter. [Frozen study design](astana_winter/protocol/frozen_design.json) · [Validation results](astana_winter/results/validation.json)

Airport observations came from the Iowa Environmental Mesonet. For the two models that also used Saryarka, the latest city report could be up to three hours old. The city archive switched from NOAA Global Hourly for training and validation to Ogimet for the final winter. Under the three-hour rule, city reports covered **84.5%** of scheduled validation half-hours and **100%** on the holdout grid. The comparison therefore reflects the station inputs and the archive change together. [Airport manifest](astana_winter/data/airport_manifest.json) · [City manifest](astana_winter/data/city_manifest.json)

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
