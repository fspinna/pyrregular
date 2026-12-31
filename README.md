![Pyrregular: irregular time series datasets and benchmarks](https://github.com/fspinna/pyrregular/blob/main/assets/images/logo_01.png?raw=true)

# Pyrregular: Irregular Time Series Datasets and Benchmarks

**Published at ICLR 2026** · benchmark of 34 datasets and 12 classifiers · `pip install pyrregular`

Pyrregular is a Python framework for irregular time series: irregularly sampled
data with uneven sampling, missing observations, signals recorded at different
times, and variable-length sequences. It provides:

- **datasets**: the 34 naturally irregular datasets of the ICLR 2026 benchmark,
  and more added over time, in one standardized format, downloaded on demand
  with `load_dataset` (`list_datasets()` shows them all);
- **a representation that keeps the irregularity**: a sparse xarray format, with
  conversions to dense arrays for sktime, aeon, tslearn and PyPOTS;
- **models and benchmarks**: ready-to-use classification and regression pipelines,
  including the 12 classifiers evaluated in the paper.

*Irregular time series made easy.*

|               | **[📖 Documentation](https://fspinna.github.io/pyrregular/)** · **[⚙️ Tutorials](https://github.com/fspinna/pyrregular/blob/main/docs/notebooks)**                                                                                                                                                                                               |
|---------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **CI/CD**     | [![build](https://github.com/fspinna/pyrregular/actions/workflows/build.yml/badge.svg)](https://github.com/fspinna/pyrregular/actions/workflows/build.yml) [![docs](https://github.com/fspinna/pyrregular/actions/workflows/sphinx.yml/badge.svg)](https://github.com/fspinna/pyrregular/actions/workflows/sphinx.yml) [![pypi publish](https://github.com/fspinna/pyrregular/actions/workflows/python-publish.yml/badge.svg)](https://github.com/fspinna/pyrregular/actions/workflows/python-publish.yml) [![models](https://github.com/fspinna/pyrregular/actions/workflows/models.yml/badge.svg)](https://github.com/fspinna/pyrregular/actions/workflows/models.yml) 
| **Code**      | [![PyPI version](https://img.shields.io/pypi/v/pyrregular.svg)](https://pypi.org/project/pyrregular/) ![PyPI - Python Version](https://img.shields.io/pypi/pyversions/pyrregular) [![!black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)                                                   |
| **Community** | [![contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg?style=flat)](https://github.com/fspinna/pyrregular/issues)                                                                                                                                                                                   |
| **Paper**     | [![ICLR 2026](https://img.shields.io/badge/ICLR-2026-4b44ce.svg)](https://openreview.net/forum?id=qetBM8nLkf) [![arXiv](https://img.shields.io/badge/arXiv-2505.06047-b31b1b.svg)](https://arxiv.org/pdf/2505.06047)                                                                                                                                                                                                              |

# Installation

You can install via pip with:

```bash
pip install pyrregular
```

For the third-party models, install all of them:

```bash
pip install "pyrregular[models]"
```

or only the family you need: `borf`, `sktime`, `tslearn`, `pypots`, `jax`
(e.g. `pip install "pyrregular[sktime]"`). The extra for each pipeline is listed in the table below.


# Quick Guide
## List datasets
If you want to see all the datasets available, you can use the `list_datasets` function:

```python
from pyrregular import list_datasets

names = list_datasets()  # ["Abf", "Ais", ...]
```


## Load a dataset
To load a dataset, you can use the `load_dataset` function. For example, to load the "Garment" dataset, you can do:

```python
from pyrregular import load_dataset

da = load_dataset("Garment").data
```

The dataset is saved in the default os cache directory, which can be found with:

```python
import pooch

print(pooch.os_cache("pyrregular"))
```

The repository is hosted at: https://huggingface.co/datasets/splandi/pyrregular/

The datasets are versioned: a data version is a tag on Hugging Face
([`data-v1`](https://huggingface.co/datasets/splandi/pyrregular/tree/data-v1),
[`data-v2`](https://huggingface.co/datasets/splandi/pyrregular/tree/data-v2)). `load_dataset` loads the latest
version known to the installed release (`data-v2` from pyrregular 0.5.0); pass `data_version` to choose one:

```python
da = load_dataset("Garment", data_version="data-v1").data
```

The results of the pyrregular paper were obtained on `data-v1`: see [Reproducing the paper](#reproducing-the-paper).

## Downstream tasks
### Classification
To use the dataset for classification, you can just "densify" it:

```python
from pyrregular import load_dataset

da = load_dataset("Garment").data
X, _ = da.irr.to_dense()
y, split = da.irr.get_task_target_and_split()

X_train, X_test = X[split != "test"], X[split == "test"]
y_train, y_test = y[split != "test"], y[split == "test"]

# We have ready-to-go models from various libraries:
from pyrregular.models.rocket import rocket_pipeline

model = rocket_pipeline
model.fit(X_train, y_train)
model.score(X_test, y_test)
```

There are several pipelines available in `pyrregular.models`:

| 💾 **Library** | 📖 Source                                                | 🔗 **Pipeline** | ℹ️ **Type**                                                   | 📦 **Extra** |
|----------------|----------------------------------------------------------|-----------------|---------------------------------------------------------------|--------------|
| `fast-borf`    | Spinnato et al. (2024)                                   | **borf**        | dictionary-based transform + **lgbm** classifier              | `borf`       |
| `fast-borf`    | [Spinnato (2026)](https://arxiv.org/abs/2609.39268)      | **iborf**       | time-aware dictionary-based transform + **ridge** classifier  | `borf`       |
| `sktime`       |                                                          | **rifc**        | interval-based transform + **lgbm** classifier                | `sktime`     |
| `diffrax`      | Kidger et al. (2020)                                     | **ncde**        | neural controlled differential equations                      | `jax`        |
| `pypots`       | Cao et al. (2018)                                        | **brits**       | bidirectional recurrent imputation network                    | `pypots`     |
| `pypots`       | Che et al. (2018)                                        | **grud**        | gated recurrent unit with decay                               | `pypots`     |
| `pypots`       | Zhang et al. (2021)                                      | **raindrop**    | graph neural network                                          | `pypots`     |
| `pypots`       | Du et al. (2023)                                         | **saits**       | self-attention-based imputation transformer                   | `pypots`     |
| `pypots`       | Wu et al. (2022)                                         | **timesnet**    | temporal 2d-variation transformer                             | `pypots`     |
| `sktime`       | Ke et al. (2017)                                         | **lgbm**        | gradient boosted tree                                         | `sktime`     |
| `sktime`       | Dempster et al. (2021)                                   | **rocket**      | kernel-based transform + **lgbm** classifier                  | `sktime`     |
| `sktime`       | Bagheri et al. (2016)                                    | **svm**         | support vector machine with distance kernel                   | `sktime`     |
| `tslearn`      | Sakoe & Chiba (1978)                                     | **knn**         | distance-based with dynamic time warping                      | `tslearn`    |
| `skorch`       | Shukla & Marlin (2021)                                   | **mtand**       | time-aware multi-time attention network (mTAND-Enc)           | `torch`      |
| `skorch`       | Horn et al. (2020)                                       | **seft**        | time-aware set function with attention (SeFT-Attn)            | `torch`      |
| `skorch`       | Shukla & Marlin (2019)                                   | **ipnet**       | time-aware interpolation-prediction network                   | `torch`      |
| `skorch`       | Che et al. (2018)                                        | **grud_time**   | gated recurrent unit with decay on the real timestamps        | `torch`      |
| `skorch`       | Vaswani et al. (2017)                                    | **transformer_time** | Transformer encoder with a continuous-time encoding      | `torch`      |
| `skorch`       | Che et al. (2018)                                        | **gru_simple**  | GRU on values, mask and time since the last observation       | `torch`      |
| `scikit-learn` |                                                          | **summary_stats** | per-signal mean, std, min, max + random forest baseline     | none         |
| `scikit-learn` |                                                          | **sampling_stats** | statistics of when each signal is observed + random forest baseline | none  |

**Notes**
- `iborf` is in `pyrregular.models.borf` (`from pyrregular.models.borf import iborf_pipeline`) and uses the
  timestamps: give it `X, _ = da.irr.to_dense(concatenate_time=True, normalize_time=True)`.
- `mtand`, `seft`, `ipnet`, `grud_time`, `transformer_time` and `gru_simple` use the real timestamps: give them
  `X, _ = da.irr.to_dense(concatenate_time=True)` (they rescale the times themselves). Each is in the
  module of the same name (e.g. `from pyrregular.models.mtand import mtand_pipeline`). They share the
  same training defaults (batch size 32, up to 1000 epochs, early stopping with patience 50, Adam with
  learning rate 0.001) and are not tuned per dataset. `grud_time` is the same model as `grud`, but
  measures the time since each observation on the real timestamps instead of in steps.
  Each one is also a plain torch module: `clf.fit_scaling(X_train)`, `x, t = clf.to_tensors(X_train)` and
  `module = clf.build_module(n_classes)` give you the tensors and the network to train with your own loop.
- `summary_stats` (`from pyrregular.models.summary_stats import summary_stats_rf_pipeline`) is a
  simple baseline: if a method does not beat it on a dataset, that dataset does not test the shape
  of the series.
- `sampling_stats` (`from pyrregular.models.sampling_stats import sampling_stats_rf_pipeline`) is the
  companion baseline: it never looks at the values, only at when each signal is observed (give it
  `X, _ = da.irr.to_dense(concatenate_time=True)`). Together the two baselines show whether a dataset
  can be solved from the values, from the sampling pattern, or from neither.
- **Time as a channel.** The pipelines that take only the values (`lgbm`, `rocket`, `rifc`, `borf`, `knn`,
  `svm`, `summary_stats`) accept any number of channels, so each has a time-aware version at no cost: give
  it the timestamps as one more channel, with `X, _ = da.irr.to_dense(concatenate_time=True, normalize_time=True)`.
  The model then treats the time like any other signal. `normalize_time=True` puts the times of each series
  between 0 and 1; without it the channel holds the raw times (seconds for dates), which keeps the duration
  of the series but has a very different scale from the values.
- `raindrop` also needs `torch-scatter`, built for your torch/CUDA version
  (see the [PyG install instructions](https://github.com/rusty1s/pytorch_scatter#installation)).
- To reproduce the paper, see [Reproducing the paper](#reproducing-the-paper). The paper's BORF
  is the aeon implementation (`pip install "pyrregular[aeon]"`).
- These pipelines wrap fast-moving third-party libraries. They are tested weekly against the latest
  versions, but an upstream release can break one between pyrregular releases; to reproduce the paper
  results exactly, pin the library versions.

### Reproducing the paper
The paper evaluates 12 classifiers on 34 datasets. `pyrregular.paper` gives that benchmark as it was run,
whatever the defaults of the release you have installed: the datasets come from `data-v1`, with the names and
the train/test split of the paper, and each model gets the input it got in the paper (the values only, or,
for NCDE, the values plus the normalised time as the last channel).

```python
from pyrregular import paper

paper.list_datasets()   # the 34 datasets
paper.list_models()     # the 12 models

X_train, y_train, X_test, y_test = paper.load("Garment", model="ROCKET")
model = paper.get_model("ROCKET").fit(X_train, y_train)
model.score(X_test, y_test)

paper.results("accuracy").loc["Garment", "ROCKET"]   # the number in the paper
```

`paper.results(metric, statistic)` returns the tables of the paper as DataFrames (one row per dataset, one
column per model; `statistic` is `"mean"` or `"std"` over the runs).

### Why your results can differ from the paper
Much has changed since the experiments of the paper, in the data and in the models. If you run a model
with the defaults of this release and compare it with the tables of the paper, expect differences.
`pyrregular.paper` removes the ones that come from the data; the ones that come from the models remain.

**The data.** The paper used `data-v1`; the default is now `data-v2`, where every dataset was rebuilt from
its source. For most datasets the values are the same. These are not:

- *Pamap2*: the train/test split is by subject (subjects 106 and 108 are the test set), so no subject is
  on both sides, and values lost when a sensor dropped out are stored as missing instead of being dropped.
- *Physionet2012*: it has the three sets of the challenge (11,988 patients), with sets A and B as training
  set and set C as test set. Values coded as -1 (unknown) are missing values.
- *Abf*: the times are the generated ones, between 0 and 1. In `data-v1` they were multiplied by 10^8 and
  truncated, which made some of them coincide.
- *Garment*, *Seabirds*, *AisVessels*: the times are in UTC, so they move by a constant (1, 3 and 4 hours).
  *Animals*, *Vehicles*: the time is a number that starts at 0 in each trajectory, not a date.
- *Mimic3*, *Ais* and *Taxi* are now `Mimic3Demo`, `AisVessels` and `PortoTaxi`.

**The inputs.** The models of the paper were given the values only, except NCDE, which also got the
normalised time. In this release `to_dense` returns numeric times as they are (before, they were
multiplied by `1e-9`), which changes the time channel of the models that use it, unless the time is
normalised.

**The models.**

- *Library versions.* The experiments ran between 2024 and 2025 on several machines and environments, and
  the model libraries (pypots, sktime, lightgbm, scikit-learn, aeon) changed in the meantime. There is no
  single environment that reproduces every number, and the pipelines here follow the current versions.
- *Randomness.* Most models have a random component and the pipelines do not fix a seed. The paper reports
  the mean over several runs; a single run falls around it (see `paper.results(metric, "std")`).
- *BORF.* The paper used the aeon implementation (`paper.get_model("BORF")`); `borf_pipeline` uses
  `fast-borf`.
- *Hardware.* The neural models are not deterministic across devices and library builds.

A deterministic model on the paper's data gives the paper's number: `LGBM` on Garment, Animals, Vehicles
and JapaneseVowels matches the tables to the fourth decimal with current libraries.

### Regression
Regression is still work in progress, but is available for some datasets:

```python
from pyrregular import load_dataset
from sklearn.pipeline import make_pipeline
from aeon.transformations.collection.dictionary_based import BORF
from sklearn.linear_model import LassoCV

da = load_dataset("Garment").data
X, _ = da.irr.to_dense()
y, split = da.irr.get_task_target_and_split("regression")

X_train, X_test = X[split != "test"], X[split == "test"]
y_train, y_test = y[split != "test"], y[split == "test"]

borf_pipeline = make_pipeline(
    BORF(),
    LassoCV(),
)
model = borf_pipeline
model.fit(X_train, y_train)
model.score(X_test, y_test)
```


# Available Datasets

| 📈 Dataset                                   | 📖 Source                                                             |
|----------------------------------------------|---------------------------------------------------------------------|
| Alembics Bowls Flasks                        | Spinnato & Landi, 2025                                              |
| AllGestureWiimoteX                           | Guna et al., 2014                                                   |
| AllGestureWiimoteY                           | Guna et al., 2014                                                   |
| AllGestureWiimoteZ                           | Guna et al., 2014                                                   |
| Animal Trajectories (Starkey Project)        | Ferrero et al., 2018                                                |
| AsphaltObstaclesCoordinates                  | Souza, 2018                                                         |
| AsphaltPavementTypeCoordinates               | Souza, 2018                                                         |
| AsphaltRegularityCoordinates                 | Souza, 2018                                                         |
| CharacterTrajectories                        | Williams et al., 2006                                               |
| DodgerLoopDay                                | Ihler et al., 2006                                                  |
| DodgerLoopGame                               | Ihler et al., 2006                                                  |
| DodgerLoopWeekend                            | Ihler et al., 2006                                                  |
| Geolife Supervised                           | Zheng et al., 2009; Zheng et al., 2008; Zheng et al., 2010          |
| GestureMidAirD1                              | Caputo et al., 2018                                                 |
| GestureMidAirD2                              | Caputo et al., 2018                                                 |
| GestureMidAirD3                              | Caputo et al., 2018                                                 |
| GesturePebbleZ1                              | Mezari & Maglogiannis, 2018                                         |
| GesturePebbleZ2                              | Mezari & Maglogiannis, 2018                                         |
| GPS Data of Seabirds                         | Browning et al., 2018                                               |
| InsectWingbeat                               | Chen et al., 2014                                                   |
| JapaneseVowels                               | Kudo et al., 1999                                                   |
| Localization Data for Person Activity        | Vidulin et al., 2010                                                |
| MelbournePedestrian                          | City of Melbourne, 2019                                             |
| MIMIC-III Clinical Database Demo             | Johnson et al., 2016; Johnson et al., 2019; Goldberger et al., 2000 |
| PAMAP2 Physical Activity Monitoring          | Reiss & Stricker, 2012                                              |
| PhysioNet 2012                               | Silva et al., 2012                                                  |
| PhysioNet 2019                               | Reyna et al., 2020                                                  |
| PickupGestureWiimoteZ                        | Guna et al., 2014                                                   |
| PLAID                                        | Gao et al., 2014                                                    |
| Porto Taxi Service Trajectories (ECML/PKDD 2015 Challenge) | Moreira-Matias et al., 2013                           |
| Productivity Prediction of Garment Employees | Imran et al., 2021                                                  |
| ShakeGestureWiimoteZ                         | Guna et al., 2014                                                   |
| SpokenArabicDigits                           | Hammami & Bedda, 2010                                               |
| T-Drive                                      | Yuan et al., 2011                                                   |
| Terrestrial vessel automatic identification system (AIS) | Grgičević, 2023                                         |
| Vehicle Trajectories (Chorochronos Archive)  | Chorochronos Archive, 2019                                          |





# Citation
If you use this package in your research, please cite the following paper:

```bibtex
@inproceedings{
    spinnato2026pyrregular,
    title={{PYRREGULAR}: A Unified Framework for Irregular Time Series, with Classification Benchmarks},
    author={Francesco Spinnato and Cristiano Landi},
    booktitle={The Fourteenth International Conference on Learning Representations},
    year={2026},
    url={https://openreview.net/forum?id=qetBM8nLkf}
}
```

