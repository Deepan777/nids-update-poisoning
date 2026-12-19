# Poisoned model updates in drift-adaptive network intrusion detection

Code for evaluating model promotion policies when an attacker poisons the traffic used to retrain a network intrusion
detector, and for a per-family promotion safeguard. The repository contains code, configuration and tests only. It
contains no datasets, trained models or result files.

## Setup

Python 3.11. The exact package versions are in `requirements.txt`; PyTorch comes from its own index.

```
python -m venv .venv
.venv\Scripts\activate            # Linux or macOS: source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The experiments were run on Windows 11 with 16 GB of memory. All confirmatory runs use the CPU.

## Data

Download the datasets from their providers and place the files as follows.

| Folder | Content | Provider |
|---|---|---|
| `data/raw/cicids2017/` | CSV files of `MachineLearningCSV.zip` | https://www.unb.ca/cic/datasets/ids-2017.html |
| `data/raw/cse_cic_ids2018/` | the ten `*_TrafficForML_CICFlowMeter.csv` files | https://www.unb.ca/cic/datasets/ids-2018.html |
| `data/raw/unsw_nb15/` | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` | https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| `data/raw/ton_iot/` | `train_test_network.csv` | https://research.unsw.edu.au/projects/toniot-datasets |
| `data/raw/edge_iiotset/` | `DNN-EdgeIIoT-dataset.csv` | https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications |

```
python -m src.data                # CICIDS2017, UNSW-NB15, ToN-IoT
python -m src.data_1b             # CSE-CIC-IDS2018, Edge-IIoTset
python -m src.order_cse           # row order for the chronological replay
python -m src.leak_audit          # single-feature screen (optional)
```

## Experiments

Run the studies in this order, because later ones check themselves against stored runs of earlier ones. The module
names follow the internal phase numbers.

| Study | Seeds | Run | Analyze |
|---|---|---|---|
| Pilot | 0-4 | `python -m src.run --grid` | `python -m src.analyze` |
| 1 | 100-109 | `python -m src.run --grid1b` | `python -m src.analyze_1b` |
| 2 | 100-109 | `python -m src.followup --smoke`, then `--grid` | `python -m src.analyze_followup` |
| 3 | 110-129 | `python -m src.phase2 --smoke`, then `--stage-b` | `python -m src.analyze_phase2` |
| 4 | 130-149 | `python -m src.phase3 --quotas`, `--smoke`, then `--main` | `python -m src.analyze_phase3` |
| 5 | 150-169 | `python -m src.phase4 --smoke`, then `--main` | `python -m src.analyze_phase4` |
| 6 | 170-199 | `python -m src.phase5 --smoke`, then `--main` | `python -m src.analyze_phase5` |

Every runner accepts `--workers N`. Results are written to `results/`. The choices that were frozen before the
confirmatory runs are included: the neural network configuration (`configs/mlp_v2_frozen.yaml`), the safety margins of
the estimating attacker (`configs/phase4_margins.yaml`) and the feature rankings (`configs/capability_*.yaml`).

Additional analyses read stored results and train no model:

```
python analysis/additional_analyses.py    # paired differences, absolute recall, limits, decomposition of Damage
python analysis/replay_rules.py           # replay of pooled and per-family rules with other tolerances
python analysis/study6_paired.py          # Study 6: paired differences and recall
python analysis/record_consistency.py     # fit of the arithmetic rule; rates recomputed by the projection
```

## Layout

- `src/policies.py`, `src/phase2.py`, `src/phase4.py`: promotion policies, the per-family safeguard
  (`protected_blind`) and its trusted-baseline variant (`protected_anchor`)
- `src/attacks.py`, `src/followup.py`, `src/phase4.py`, `src/phase5.py`: crafting, projection onto consistent records,
  adaptive attackers, the sender-only attacker
- `src/stream.py`, `src/metrics.py`: drift streams and measures
- `configs/`: every setting, byte-identical to the files used for the reported runs

## Notes

- `python -m pytest tests` runs the tests. Tests that need the cleaned data or stored results are skipped without them.
- The confirmatory runners require a clean git working tree and check the hashes of their configuration files. Do not
  convert line endings in `configs/`.
- Comments refer to study protocols (`PREREG_*.md` and "study protocol"), which are not part of this repository. The
  runners record an empty protocol hash.
