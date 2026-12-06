# Self-Tuning Physics-Informed Digital Twin for Photovoltaic Power Prediction Under Sensor Faults

Code, results, and the offline digital twin for the paper of the same name. This repository is an **anonymized** reproducibility record prepared for peer review: author names, affiliations, and the target venue are intentionally omitted.

## What the paper does

Rooftop photovoltaic (PV) systems spread fastest where monitoring is weakest: histories are short, irradiance sensors are often missing, and installed ones drift or fail. This work presents a self-tuning, physics-informed digital twin for such systems and tests which sensor errors it absorbs unaided. A physics core gives the expected power from metadata; a physics-residual Extra Trees learner, chosen on validation data, corrects it; an hourly factor from the measured power keeps it up to date; adaptive conformal inference sets the prediction intervals; and numerical weather prediction (NWP) extends it to 24 h ahead. A sensor-health layer repairs, recalibrates, and fuses a faulty pyranometer with online weather.

On 67 systems in three climates, the self-tuned physics core predicted monthly energy within a median 0.5–1.1% without training data; with one year of data the twin reached a median hourly nMAE of 0.9, 3.2, and 4.7% of nameplate, its 80% intervals covered 79–80% of hours, and Diebold–Mariano tests found it more accurate than the baselines. Self-tuning absorbed slow pyranometer errors (offsets, drift, soiling); the sensor-health layer was needed for hour-to-hour errors, about halving the error under heavy noise and cutting a real station failure from 9.2 to 2.9%. With causal NWP at one site, the 1-, 6-, and 24-h forecasts had an nMAE of 2.7, 4.1, and 4.5%.

## Repository layout

```
self-tuning-pv-digital-twin/
├── data/
│   └── DATASET_README.txt   How to obtain the public datasets (not redistributed here)
├── code/
│   ├── pvtwin_paper_colab.py   Complete pipeline in one file (Google Colab); builds every figure and table
│   ├── CODE_README.md
│   └── requirements.txt
├── digital_twin/
│   └── PV_Digital_Twin_dashboard.html   Self-contained offline digital twin (open in a browser)
├── results/
│   ├── figures/             All paper figures (PNG and vector PDF)
│   └── tables/              All tables as CSV (tables/csv) and LaTeX (tables/latex), plus all_tables.xlsx
├── CITATION.cff
└── LICENSE                  MIT (code). Datasets keep their original providers' terms.
```

## Datasets

All datasets used are public and are **not** redistributed here; obtain them from their original sources (see `data/DATASET_README.txt`): the DKASC (Alice Springs) archive, the HKUST rooftop dataset, the BR-PVGen dataset, hourly Open-Meteo and NASA POWER weather, and the World Bank/ESMAP Pakistan solar measurements.

## Reproducing the results

The whole study runs from one file. In Google Colab, upload `code/pvtwin_paper_colab.py` and run `%run pvtwin_paper_colab.py` to rebuild every figure and table from the cached intermediate results, or run `%run pvtwin_paper_colab.py full` with the datasets to rerun every experiment end to end (several hours). The file writes the core library, the per-table and per-figure experiment scripts, runs them in order, and collects the figures and tables. See `code/CODE_README.md`. Dependencies are in `code/requirements.txt`.

## Offline digital twin

`digital_twin/PV_Digital_Twin_dashboard.html` is a self-contained offline interface — open it in any browser, no server or internet needed. It shows, per system, the predicted power with its interval, the forecasts ahead, the sensor state, and the health indicators described in the paper.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The datasets keep their original providers' terms.
