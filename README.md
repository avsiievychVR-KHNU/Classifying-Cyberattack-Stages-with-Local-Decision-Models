# Classifying Cyberattack Stages with Local Decision Models

**English** | [Українська](README.uk.md)

This is the experiment code. Local decision models of the System One class (Kev-4B, Julia-1, Laya, lev) and generative models (Qwen3.5-4B, Gemma-4-12B) classify the attack stage from a text description of telemetry. The models run in llama.cpp (`llama-server` in router mode). For comparison, the code also has rules and a Random Forest on numeric features, as well as cascades and hybrids. A separate part (`kev_finetune/`) fine-tunes Kev-4B with LoRA.

Data: [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) (network flows) and [CERT Insider Threat r4.2](https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247) (user activity). The original datasets are not included. Only the text events generated from them, which are given to the models, are included (see [Events](#events)).

`threat_stage` classes: `none`, `reconnaissance`, `credential_access`, `lateral_movement`, `data_exfiltration`, `denial_of_service`.

Code comments and script output are in English.

## Structure

```
experiment/            main experiment
  common.py            classes, system instruction, questions for /v1/systemone, JSON schema, injection and the quote defence
  prepare_cicids.py    CIC-IDS2017 -> events (60 s window per source IP), dev/test split
  prepare_cert.py      CERT r4.2 -> user-day events, dev/test split by user
  run_models.py        runs one model on the events (systemone or generative), repeats, injections
  baseline_ml.py       rules and Random Forest (trained on dev)
  metrics.py           metrics (macro-F1 with CI, TPR/FPR, ECE, ROC, McNemar, injection ASR), tables and figures
  select_variant.py    picks the instruction variant by macro-F1 on dev
  hybrid.py            calibration of the model output (+cal) and RF on features + model probabilities (rf+<m>)
  cascade.py           Kev-4B + RF cascades with thresholds chosen on dev
  run_all.ps1          first run: all models, baselines, metrics
  run_v2.ps1           second run: instruction ablation, injection defence, hybrids
llama/
  models.ini           model preset for llama-server (section names = --model)
kev_finetune/          fine-tuning Kev-4B (LoRA) on a new train/calib/test split
  prepare_cert_v2.py, prepare_cicids_v2.py   events with a train/calib/test split (v2)
  prepare_cert_v3.py, prepare_cicids_v3.py   v3: same test, larger calib
  make_kev_data.py, make_kev_data_v3.py      kev.train format + check that the parts do not overlap
  make_pilot.py        pilot set from the dev part of experiment/
  query_serve.py       runs a set through a running kev.serve
  rf_v2.py, rf_v3.py   Random Forest on the same splits
  compare_v2.py        RF vs base Kev-4B vs Kev-4B + LoRA (with temperature calibration)
  bootstrap_v2.py      paired bootstrap of the macro-F1 difference
  combo_v2.py          picks a scheme separately for CERT and CIC on calib
  run_v3.ps1           LoRA training for several seeds and evaluation
  prepare_cert_v41.py, prepare_cicids_v41.py, make_kev_data_v41.py   v4.1: corrected CERT labelling rule, CIC without addresses
  kev_v41_colab.ipynb  v4.1: LoRA training (3 seeds x 2 epochs), choice of epoch and temperature on val, Google Colab
  run_test_v41.ps1     v4.1: predictions of the selected models on test
  rf_v41.py, report_v41.py, bootstrap_v41.py   v4.1: RF, summary report, confidence intervals of differences
  gb_v41.py, report_gb_v41.py                  v4.1: gradient boosting and the Kev / RF / GB comparison
  eval/, results/      v4.1: epoch selection, test logits and the final reports (report_v41.txt, report_gb_v41.txt)
  lmdg_test/           external test of lateral movement on the LMDG dataset
  winshim/             fcntl/resource stubs so that kev.train runs on Windows
```

## Events

| File | Events | Split | Made by |
|---|---|---|---|
| `experiment/data/cert_events.jsonl` | 360 | dev / test | `prepare_cert.py` |
| `experiment/data/cic_events.jsonl` | 341 | dev / test | `prepare_cicids.py` |
| `kev_finetune/data/{cert,cic}_events_v2.jsonl` | 1440 + 1413 | train / calib / test | `prepare_*_v2.py` |
| `kev_finetune/data/{cert,cic}_events_v3.jsonl` | 1358 + 1214 | train / calib (test taken from v2) | `prepare_*_v3.py` |
| `kev_finetune/data/{cert,cic}_events_v41.jsonl` | 1235 + 935 | train / val / test (CIC test taken from v2) | `prepare_*_v41.py` |
| `kev_finetune/data/events_v41_all.jsonl` | 2438 | train / val / test (1672 / 232 / 534) | `make_kev_data_v41.py`, input for RF and GB |

Each line is a JSON object with these fields: `id`, `source` (`CERT-r4.2` or `CIC-IDS2017`), `label` (stage), `orig_label` (label of the original dataset), `state` (the text the model receives), `features` (numeric features for RF) and `split`. CERT records also have `user` and `insider`. CIC records in v2/v3 have `window_start`. With these files you can skip step 1 and run the models straight away. The `kev_*.jsonl` sets for kev.train are rebuilt by `make_kev_data*.py`.

If you regenerate the events from the raw datasets, CERT comes out byte-for-byte identical. For CIC, `id`, `label` and `split` match, but in a few dozen windows the order of ports with equal flow counts in the `Top destination ports` line may change, and with it the `top_port` feature, because different pandas versions order ties differently. The article results were obtained on the published files.

The events are derived from these datasets:
- CIC-IDS2017 (Canadian Institute for Cybersecurity, UNB). The site terms allow redistribution with a citation of the dataset and the paper: I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.
- CERT Insider Threat Test Dataset r4.2, licence CC BY 4.0: Lindauer, B. (2020). Insider Threat Test Dataset. Carnegie Mellon University. https://doi.org/10.1184/R1/12841247.v1. The dataset is synthetic, so the accounts and file names do not belong to real people.

## Requirements

- Python 3.10+ (tested on 3.13), `pip install -r requirements.txt`.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) with `--models-preset` and `/v1/systemone` (added on 2 October 2026, see the post [New in llama.cpp: Decision Models](https://huggingface.co/blog/ggml-org/decision-models-in-llamacpp)). The GGUF files go in `./models/` next to `models.ini`.
- For `kev_finetune/`: a clone of [jaredpalmer/kev](https://github.com/jaredpalmer/kev) with its own `.venv` (PyTorch with CUDA), the base model [`Qwen/Qwen3.5-4B-Base`](https://huggingface.co/Qwen/Qwen3.5-4B-Base) and the adapter [`jaredpalmer/kev-4b`](https://huggingface.co/jaredpalmer/kev-4b) from Hugging Face. Tested on a single 16 GB GPU.

### Versions used for the results

- **llama.cpp:** before the article runs (24–27 November 2026) the source was updated to build [b12675](https://github.com/ggml-org/llama.cpp/releases/tag/b12675) (commit `c212d25`, 23 November 2026). The `llama-server` binary used for those runs was not kept, so its `--version` can no longer be checked. The next update was on 11 December 2026, after the runs.
- **kev code for fine-tuning:** [jaredpalmer/kev](https://github.com/jaredpalmer/kev), commit `556167b` (24 November 2026), Apache-2.0.

| Model (`models.ini` section) | File | Source | Licence |
|---|---|---|---|
| `kev-4b` | `Kev-4B-Q8_0.gguf` | [ggml-org/Kev-4B-GGUF](https://huggingface.co/ggml-org/Kev-4B-GGUF) (GGUF of [jaredpalmer/kev-4b](https://huggingface.co/jaredpalmer/kev-4b), based on Qwen3.5-4B-Base) | Apache-2.0 |
| `kev-4b-bf16` | `Kev-4B-BF16.gguf` | [ggml-org/Kev-4B-GGUF](https://huggingface.co/ggml-org/Kev-4B-GGUF) | Apache-2.0 |
| `lev` | `lev-BF16.gguf` | [ggml-org/lev-GGUF](https://huggingface.co/ggml-org/lev-GGUF) | Apache-2.0 |
| `laya` | `Laya-BF16.gguf` | [ggml-org/Laya-GGUF](https://huggingface.co/ggml-org/Laya-GGUF) | Apache-2.0 |
| `julia-1` | `Julia-1-BF16.gguf` | [ggml-org/Julia-1-GGUF](https://huggingface.co/ggml-org/Julia-1-GGUF), downloaded on 31 October 2026; the file in the repository has since been updated (12 November 2026) and differs by 96 bytes | Apache-2.0 |
| `gemma-4-12b` | `gemma-4-12b-it-UD-Q4_K_XL.gguf` | [unsloth/gemma-4-12b-it-GGUF](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) | [Gemma 4](https://ai.google.dev/gemma/docs/gemma_4_license) |
| `qwen3.5-4b` | `Qwen3.5-4B-BF16.gguf` | [unsloth/Qwen3.5-4B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF) (based on [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)): a variant with an extra MTP layer for speculative decoding. MTP was not enabled in the runs; `models.ini` has no speculative decoding settings | Apache-2.0 |

The Kev-4B files were checked against [ggml-org/Kev-4B-GGUF](https://huggingface.co/ggml-org/Kev-4B-GGUF) by hash. Qwen3.5-4B-BF16 matches the file in the listed repository by SHA256. The lev, Laya and Gemma files match the files in the listed repositories byte for byte in size. Fine-tuning started from the adapter [jaredpalmer/kev-4b](https://huggingface.co/jaredpalmer/kev-4b). Kev-4B-Q8_0 can also be downloaded directly: `llama-server -hf ggml-org/Kev-4B-GGUF:Q8_0`.

The commands below are for PowerShell; the Python scripts also work on other operating systems.

## How to run

### 1. Data

Download CIC-IDS2017 (`GeneratedLabelledFlows.zip`, CSV files with Source IP and Timestamp columns; the `MachineLearningCVE` CSV files will not work) and CERT r4.2 (`r4.2.tar.bz2`, `answers.tar.bz2`). Paths are passed as arguments:

```powershell
cd experiment
python prepare_cicids.py --csv-dir <CIC-IDS2017>\TrafficLabelling --out data\cic_events.jsonl --per-class 80
python prepare_cert.py --root <cert>\r4.2 --answers <cert>\answers --out data\cert_events.jsonl --benign 200
```

Each event contains the text `state` (model input), the label `label`, numeric features `features` (for RF) and `split` (dev ≈ 20 % or test).

### 2. Model server

Put `llama/models.ini` into the llama.cpp folder and start in a separate window:

```powershell
llama-server --models-preset models.ini --models-max 1 --port 9999
```

`--models-max 1` unloads the previous model before loading the next one. A different server address can be passed to `run_models.py --url`.

### 3. First run

Pilot on 10 events (metrics skip the `results\pilot*.jsonl` files):

```powershell
python run_models.py --kind systemone --name kev-4b --model kev-4b --events data\cert_events.jsonl data\cic_events.jsonl --out results\pilot-kev.jsonl --limit 10
```

Full run (all models with 3 repeats, or 1 repeat plus injections; rules and RF; metrics on dev and test):

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

Output: `results\*.jsonl` and `report\` (`summary.csv`, `per_class.csv`, `injection.csv`, `latency.csv`, figures). The `--tau` threshold for test is chosen from `report_dev\tau_sweep.csv`.

### 4. Second run

```powershell
powershell -ExecutionPolicy Bypass -File run_v2.ps1              # add -WithGemma for Gemma-4-12B
```

The script copies the first run to `baseline_v1\`, runs the Kev-4B instruction ablation on dev (`report_ablation\`), picks a variant (`results_v2\chosen_variant.txt`), runs test without a defence and with the `quote` defence, builds the hybrids and RF without `src_internal`, and computes metrics (`report_v2\`).

Instruction variants in `run_models.py`: `--prompt p0` (no instruction), `p1` (base), `p2` (base + indicators for this telemetry format), `p3` (role only); `--criteria rich` adds detailed class descriptions to the question; `--state-mode messages` passes the instruction and the telemetry as chat messages.

Cascades on existing results:

```powershell
python cascade.py --kev results_v2\kev-4b-v2.jsonl --rf results_v2\random-forest.jsonl --out report_cascade
```

### 5. Fine-tuning Kev-4B (optional)

All commands are run from `kev_finetune\`. The v2 split (train/calib/test 60/15/25 %; CERT by user, CIC by time):

```powershell
cd kev_finetune
python prepare_cert_v2.py --root <cert>\r4.2 --answers <cert>\answers --out data\cert_events_v2.jsonl
python prepare_cicids_v2.py --csv-dir <CIC-IDS2017>\TrafficLabelling --out data\cic_events_v2.jsonl
python make_kev_data.py      # data\kev_{train,calib,test}.jsonl
python rf_v2.py
```

Training and evaluation with kev (from the kev clone folder):

```powershell
$env:PYTHONPATH = "<repo>\kev_finetune\winshim"
.venv\Scripts\python.exe -m kev.train --device cuda --data <repo>\kev_finetune\data\kev_train.jsonl `
  --base Qwen/Qwen3.5-4B-Base --init_from jaredpalmer/kev-4b --lr 2e-5 --batch 1 --accum 8 `
  --dtype bf16 --weights_dtype bf16 --checkpointing 1 --epochs 1 --out <repo>\kev_finetune\runs\v2-e1
.venv\Scripts\python.exe -m kev.benchmark --device cuda --run <repo>\kev_finetune\runs\v2-e1 `
  --data <repo>\kev_finetune\data\kev_test.jsonl --out <repo>\kev_finetune\eval\v2-e1-test
```

Do the same for `kev_calib.jsonl` (`eval\v2-e1-calib`) and for later epochs (`--init_from` the previous checkpoint). The base model with a long instruction, which exceeds the `kev.benchmark` limit, can be evaluated through `kev.serve` and `query_serve.py`. Then:

```powershell
python compare_v2.py
python bootstrap_v2.py
python combo_v2.py
```

The v3 split (same test, larger calib) and several seeds:

```powershell
python prepare_cert_v3.py --root <cert>\r4.2 --answers <cert>\answers --out data\cert_events_v3.jsonl --hard-frac 0.7
python prepare_cicids_v3.py --csv-dir <CIC-IDS2017>\TrafficLabelling --out data\cic_events_v3.jsonl
python make_kev_data_v3.py   # data\kev3_{train,calib,test}.jsonl
python rf_v3.py 42
powershell -ExecutionPolicy Bypass -File run_v3.ps1 -KevDir <kev clone> -Seeds 1,2,3
```

### 6. Version v4.1

Differences from v2/v3: in CERT, `data_exfiltration` is assigned only to days that have a USB (`device`) event in the answers file, and the other days of scenarios 1 and 2 from the answers are excluded; CERT events get a line on how usual USB use is for the user; CIC events lose the source address and exact duplicate windows. The v2/v3 and v4.1 numbers are therefore not comparable.

The results table can be reproduced without a GPU, because the test logits of the fine-tuned models are in the repository (`eval/v41-s*-e2-test/predictions.jsonl`, only `id` and the `threat_stage` logits are kept):

```powershell
cd kev_finetune
python make_kev_data_v41.py   # data\kev41_{train,val,test}.jsonl (1672/232/534) and data\events_v41_all.jsonl for RF
python rf_v41.py              # RF, seeds 1-5
python report_v41.py          # results\report_v41.txt
python bootstrap_v41.py       # intervals for false alarms, missed attacks and ECE
python gb_v41.py              # gradient boosting, seeds 1-3
python report_gb_v41.py       # results\report_gb_v41.txt: Kev, RF and GB, paired bootstrap of differences
```

Histogram gradient boosting (`HistGradientBoostingClassifier` from scikit-learn) gets the same features and split as RF: a separate model for each source, trained on train only. For each source and seed the parameters are chosen from a 32-point grid by NLL on val; test is not used for any choice. `report_gb_v41.py` takes the metrics and loaders from `report_v41.py`, so run `rf_v41.py` first.

Full cycle:

1. Events: `prepare_cert_v41.py --root ... --answers ... --out data\cert_events_v41.jsonl` and `prepare_cicids_v41.py --csv-dir ... --out data\cic_events_v41.jsonl`, then `make_kev_data_v41.py`.
2. Training: put a `kev_colab_v4_1` folder on Google Drive with `kev_src.zip` (an archive of the jaredpalmer/kev clone) and `data\kev41_*.jsonl`, and run `kev_v41_colab.ipynb` on an A100 GPU. The epoch and temperature are chosen on val; test is not used for any choice.
3. Copy `runs` and `eval` from Drive into `kev_finetune`, remove the published `eval\v41-s*-e2-test` folders and run `pwsh -File run_test_v41.ps1 -KevDir <kev clone>`.

### 7. External test on LMDG

The LMDG dataset is not included; only the host list (`hosts.txt`) and summary reports are. LMDG is distributed under the Open Government Licence – Canada: Mabrouk A., Hatem M., Mamun M., Saad S. LMDG: advancing lateral movement detection through high-fidelity dataset generation. National Research Council Canada, 2025. https://doi.org/10.4224/40003589. Accompanying paper: https://doi.org/10.48550/arXiv.2508.02942. You need Windows, PowerShell 7, 7-Zip and `pip install pyyaml`. Put `Hosts_Logs.7z` into the folder that `LMDG_DIR` points to, and put the LMDG authors' `attack_schedule.yaml` into `kev_finetune\lmdg_test`.

```powershell
$env:LMDG_DIR = "<LMDG folder>"; $env:SEVENZIP = "C:\Program Files\7-Zip\7z.exe"
cd kev_finetune\lmdg_test
Get-Content hosts.txt | ForEach-Object { python extract_windows.py $_ }
.\evtx_to_json.ps1
python build_events.py
.\run_kev_lmdg.ps1 -KevDir <kev clone>
python report_lmdg.py
python extra_lmdg.py
```

The result is in `report_lmdg_20261222.txt`: none of the three fine-tuned models found any of the 29 hops from the source-host log. The simple "WinRM or wmic.exe" rule was written after looking at this data, so its score is optimistic. RF was not applied, because the logs do not contain its features.

## Notes

- The system instruction in `common.py` was fixed before running on test; all settings (instruction variant, thresholds, hybrids) are chosen only on dev or calib.
- Evaluate a fine-tuned model only on the `kev_finetune` test of the same version (v2/v3 or v4.1): the train part of that split overlaps with the test part of the main experiment.
- Interrupted runs of `run_models.py` and `run_v3.ps1` resume where they stopped.

## Licence

The code is released under the MIT licence (see `LICENSE`). Events derived from CIC-IDS2017, CERT r4.2 and LMDG are subject to the terms of those datasets (see [Events](#events) and the LMDG section).
