# Snowfall onset at Astana airport

Can a dry weather report at Astana International Airport tell us whether snow will be falling there half an hour later? This benchmark compares five ways to answer that question using archived UACC airport observations. Two models also use measurements from the nearby Saryarka station.

## Try one forecast

From the repository root, run this with Python 3.12. It checks the scores for the entire holdout and prints one archived forecast, using only the standard library.

```bash
python3.12 tools/verify_results.py --issue 2025-12-15T20:00:00+05:00
```

At 20:00 Astana time on December 15, 2025, the boosted trees using both stations estimated a 33.43% chance of snow, above their 27.72% alert threshold. Airport-only logistic regression put it at 8.78%, below its 31.60% threshold. The 20:30 airport report recorded falling snow.

## What happened in the final winter?

Of 7,248 scheduled half-hours in 2025/26, 5,145 met the scoring rules. Snow onset occurred in 165 of those cases (3.2%). The boosted trees using both stations won on validation and caught 9 of the 165 holdout onsets. Airport-only logistic regression caught 14 (8.5%) with 23 false alerts. Airport-only boosted trees had the best average precision, which measures how well the forecast scores rank snow onsets across thresholds. [Coverage by winter](astana_winter/results/Astana_Winter_Coverage.csv)

| Candidate | Hits | Misses | False alerts | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Monthly onset frequency | 0 | 165 | 0 | 0.029 |
| Logistic regression, airport | 14 | 151 | 23 | 0.202 |
| Boosted trees, airport | 13 | 152 | 25 | 0.209 |
| Logistic regression, airport and city | 13 | 152 | 28 | 0.192 |
| Boosted trees, airport and city | 9 | 156 | 31 | 0.189 |

![Monthly observed snow onsets, hits and false alerts in the 2025/26 holdout winter](docs/figures/holdout.png)

## How the benchmark works

An eligible case starts with a UACC report showing no falling precipitation. The label is positive if the airport reports pure falling snow or snow grains exactly 30 minutes later. A dry or rain-only endpoint counts as negative. A missing endpoint, mixed precipitation or an ambiguous weather code leaves the case unscored. The reports leave the exact onset time between those moments unknown.

Each winter runs from November through March. We trained on 2018/19–2022/23, chose alert thresholds on 2023/24–2024/25, and held out 2025/26. The validation rule favored the most hits within a budget of two false alerts per calendar week. We fixed the thresholds before scoring the holdout. The city station contributed reports up to three hours old. The archives record observation times, so the time available to act on a forecast is unknown.

[Study design](astana_winter/protocol/frozen_design.json) · [Validation results](astana_winter/results/validation.json) · [Holdout results](astana_winter/results/test.json) · [Paired city-station comparison](astana_winter/results/paired_city_diagnostics.json)

## Run the tests or rebuild from source

To run the benchmark tests, install the pinned scientific Python packages in a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r astana_winter/requirements.txt
python -m unittest discover -s astana_winter/tests -v
```

For a full rebuild, run the following in that environment. A temporary copy keeps the published results available for comparison. Archive requests need network access and upstream records may have been revised.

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

Airport observations came from the Iowa Environmental Mesonet. NOAA Global Hourly supplied Saryarka reports for development, and Ogimet supplied them for the holdout. This archive change matters when interpreting city feature availability. The source manifests record station selection and coverage.

[Airport manifest](astana_winter/data/airport_manifest.json) · [City manifest](astana_winter/data/city_manifest.json) · [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml?network=KZ__ASOS) · [NOAA Global Hourly](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) · [Ogimet SYNOP archive](https://www.ogimet.com/getsynop_help.phtml.en)
