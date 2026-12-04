# Snowfall onset at Astana airport

Can a dry weather report at Astana International Airport tell us whether snow will be falling there half an hour later? This benchmark compares five ways to answer that question using archived UACC airport observations. Two models also use measurements from the nearby Saryarka station.

## What happened in the final winter?

The 2025/26 holdout contained 5,145 eligible half-hours and 165 observed snow onsets. The airport and city boosted trees performed best during validation. In the holdout, the simpler airport-only logistic regression caught more onsets and made fewer false alerts. Both models missed most of the observed onsets.

| Candidate | Hits | Misses | False alerts | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Monthly onset frequency | 0 | 165 | 0 | 0.029 |
| Logistic regression, airport | 14 | 151 | 23 | 0.202 |
| Boosted trees, airport | 13 | 152 | 25 | 0.209 |
| Logistic regression, airport and city | 13 | 152 | 28 | 0.192 |
| Boosted trees, airport and city | 9 | 156 | 31 | 0.189 |

![Monthly observed snow onsets, hits and false alerts in the 2025/26 holdout winter](docs/figures/holdout.png)

## How the benchmark works

An eligible case starts with a UACC report showing no falling precipitation. The label is positive if the airport reports pure falling snow or snow grains exactly 30 minutes later. A missing endpoint, mixed precipitation or an ambiguous weather code leaves the case unscored. The reports identify weather at the airport at two moments. They leave the exact onset time between those moments unknown.

Each winter runs from November through March. Five winters starting in 2018 supplied the training data. The next two supplied validation data. Each candidate chose its threshold on validation data under a budget of two false alerts per calendar week. Those thresholds were fixed before evaluating the final winter. The city station contributed reports up to three hours old. Archive timestamps describe when observations were made. Their arrival times are unknown.

[Study design](astana_winter/protocol/frozen_design.json) · [Validation results](astana_winter/results/validation.json) · [Holdout results](astana_winter/results/test.json) · [Paired city-station comparison](astana_winter/results/paired_city_diagnostics.json)

## Reproduce the scores

From the repository root, use Python 3.12 to recalculate the published holdout scores from the archived predictions. This command runs offline with the standard library.

```bash
python3.12 tools/verify_results.py
```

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
