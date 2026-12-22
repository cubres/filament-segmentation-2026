# Solar Threads: finding filaments on the Sun

A CPU baseline for the Kaggle competition [Filament Segmentation 2026](https://www.kaggle.com/competitions/filament-segmentation-2026): find each dark filament in a solar image and give it its own mask. It uses classical image processing, with no pretrained weights and no outside labels.

![Held-out PQ for the validation of version 3](assets/v3-validation-pq.png)

## Result

| Version | Official public score | Note |
|---|---|---|
| 2 | 0.08 | Dark-core growth |
| 3 | **0.12** | Keeps large, high-contrast components. Held-out PQ rose from 0.0963 to 0.1297 on 192 images |

It is a working baseline and claims no competitive rank. It can miss faint filaments and thin edges, and can merge nearby objects.

## Method

A wide blur estimates the local brightness and a small blur reduces noise. Their difference picks out dark structures on the disk. A faint region is kept only if it contains a strong dark core. See [validation](docs/validation.md).

## What is here

| Path | Contents |
|---|---|
| [source/](source) | The method and the plot scripts |
| [notebook/](notebook) | Kaggle notebooks |
| [tests/](tests) | Contract tests on synthetic arrays |
| [evidence/](evidence) | Score receipts and measurements |
| [docs/](docs), [research/](research) | Validation notes and a later holdout study |

Working log: [CHANGELOG.md](CHANGELOG.md) and [docs/LOG.md](docs/LOG.md).

## How to run

Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests need no competition data. To run the whole method, open `notebook/notebook24a4dce69e-v3.ipynb` on Kaggle, attach the competition data and run all cells on a CPU. The public copy is [this Kaggle notebook](https://www.kaggle.com/code/prvsiyan/notebook24a4dce69e).

## Credits and licence

- [Host self-evaluation notebook](https://www.kaggle.com/code/azimahmadzadeh/self-evaluation-notebook): the PQ matching rules.
- [Panoptic Segmentation](https://arxiv.org/abs/1801.00868): the metric.
- [MAGFiLO data paper](https://doi.org/10.1038/s41597-024-03876-y): the annotations.
- [Sijan Regmi's CPU baseline](https://github.com/regmi-sijan/solar-filament-segmentation-2026): earlier work with local contrast. No code or predictions were copied.

Our code and text are under the [MIT license](LICENSE). Competition data is not included and has its own terms. The illustration in `assets/` is generated and is not an observation.
