# Forecasting Inside Out: Notebooks

Runnable notebooks behind the [Forecasting Inside Out](https://forecastinginsideout.substack.com) newsletter. Each one takes a new paper or model in time series forecasting, explains the mechanism, rebuilds a small version, and tests it on real data on a laptop CPU.

These are small-scale tests, not reproductions. Each notebook says what it changes from the paper and ends with a "What this run found" section that compares its results with the paper's own numbers, including where they don't match.

## Notebooks

| Notebook | Paper or model | Post |
|---|---|---|
| [Zero-shot forecasting by simulation alone](notebooks/2026-01/01_sarsim0_zero_shot_by_simulation.ipynb) | [arXiv 2601.00970](https://arxiv.org/abs/2601.00970) | [January 2026](https://forecastinginsideout.substack.com/p/january-2026-the-month-forecasters) |
| [Diversified inference scaling](notebooks/2026-01/02_diversified_inference_scaling.ipynb) | [arXiv 2601.17376](https://arxiv.org/abs/2601.17376) | [January 2026](https://forecastinginsideout.substack.com/p/january-2026-the-month-forecasters) |
| [Electricity prices: hybrid, online learning and BOA](notebooks/2026-01/03_epf_hybrid_online_boa.ipynb) | [arXiv 2601.02856](https://arxiv.org/abs/2601.02856) | [January 2026](https://forecastinginsideout.substack.com/p/january-2026-the-month-forecasters) |
| [Toto vs Chronos-2 on German prices: accuracy, calibration and the tails](notebooks/2026-02/01_toto_vs_chronos2_german_prices.ipynb) | [Toto 0.2.0](https://github.com/DataDog/toto/releases) | [February 2026](https://forecastinginsideout.substack.com/p/february-2026-size-was-not-the-secret) |
| [Reverso (2.6M) vs Chronos-2 (120M) on German prices](notebooks/2026-02/02_reverso_vs_chronos2_german_prices.ipynb) | [arXiv 2602.17634](https://arxiv.org/abs/2602.17634) | [February 2026](https://forecastinginsideout.substack.com/p/february-2026-size-was-not-the-secret) |
| [Information or size? A Pareto view, Germany and Belgium](notebooks/2026-02/03_information_vs_size_pareto.ipynb) | LEAR, Reverso, Chronos-2, Chronos-3 | [February 2026](https://forecastinginsideout.substack.com/p/february-2026-size-was-not-the-secret) |
| [Information or size, in 2024? The same test on a newer German year](notebooks/2026-02/03b_information_vs_size_2024.ipynb) | LEAR, Reverso, Chronos-2, Chronos-3 | [February 2026](https://forecastinginsideout.substack.com/p/february-2026-size-was-not-the-secret), follow-up |
| [Does Chronos-2 need all 12 layers?](notebooks/2026-02/04_chronos2_layer_removal.ipynb) | [arXiv 2602.01605](https://arxiv.org/abs/2602.01605) | [February 2026](https://forecastinginsideout.substack.com/p/february-2026-size-was-not-the-secret) |
| [Chronos-3 from the inside out](notebooks/chronos-3/chronos3_from_the_inside_out.ipynb) | [amazon/chronos-3-base](https://huggingface.co/amazon/chronos-3-base) | [Medium deep dive](https://medium.com/@alexnedyalkov/chronos-3-from-the-inside-out-how-a-sentence-steers-a-forecaster-211ea554df65) |
| [Statement order test](notebooks/chronos-3/tests/statement_order_test.py) | Chronos-3 text input | Same article, "Does more text hurt?" |

## How to Run

```bash
git clone https://github.com/AlexNedyalkov/forecasting-inside-out.git
cd forecasting-inside-out
python3.12 -m venv .venv          # Python 3.12 (on Windows: py -3.12 -m venv .venv)
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python data/download.py
python data/download_2024.py     # only for notebook 03b
jupyter lab
```

**Toto notebook (February, 01):** Toto 0.2.0 needs older versions of torch and transformers than chronos-forecasting 3.0, so it has its own environment:

```bash
python3.12 -m venv .venv-toto
# Windows: .venv-toto\Scripts\activate    macOS/Linux: source .venv-toto/bin/activate
pip install -r requirements-toto.txt
```

The first run of a notebook also downloads the model weights from Hugging Face (Chronos-2 is about 500 MB). On Windows, statistical baselines run with `n_jobs=1`, which the notebooks already set.

The statement order test runs from the repository root:

```bash
python notebooks/chronos-3/tests/statement_order_test.py            # all versions
python notebooks/chronos-3/tests/statement_order_test.py --example  # the series shown in the article
```

## Data

No data is stored in this repository. `data/download.py` fetches it from the original publishers:

- **German day-ahead electricity prices, 2012–2017**, with the load and wind + solar forecasts: Lago, Marcjasz, De Schutter & Weron (2021), *Open-access benchmark dataset for day-ahead electricity prices*, [doi:10.5281/zenodo.4624805](https://doi.org/10.5281/zenodo.4624805).
- **Belgian day-ahead electricity prices, 2011–2016**, with day-ahead forecasts of France's generation and load, from the same benchmark (the file BE.csv).
- **German (DE-LU) day-ahead electricity prices, October 2021 to 2024**, with the day-ahead wind + solar forecast, for notebook 03b: Bundesnetzagentur | [SMARD.de](https://www.smard.de), fetched by `data/download_2024.py` (no API key needed).
- **M4 hourly**, the 414 hourly series of the M4 competition, from Amazon's [Chronos datasets](https://huggingface.co/datasets/autogluon/chronos_datasets) on Hugging Face.

## License

Code: MIT (see [LICENSE](LICENSE)). The datasets and model weights keep their own licenses.

Alex Nedyalkov · [Substack](https://forecastinginsideout.substack.com) · [Medium](https://medium.com/@alexnedyalkov)
