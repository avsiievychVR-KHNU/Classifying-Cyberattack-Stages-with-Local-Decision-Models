# Класифікація стадій кібератак локальними моделями рішень

[English](README.md) | **Українська**

Код експерименту: локальні моделі рішень (System One: Kev-4B, Julia-1, Laya, lev) і генеративні моделі (Qwen3.5-4B, Gemma-4-12B) класифікують стадію атаки за текстовим описом телеметрії. Моделі запускаються через llama.cpp (`llama-server` у router-режимі). Для порівняння є правила та Random Forest на числових ознаках, а також каскади й гібриди. Окрема частина (`kev_finetune/`) донавчає Kev-4B через LoRA.

Дані: [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) (мережеві потоки) і [CERT Insider Threat r4.2](https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247) (дії користувачів). Вихідні набори в репозиторій не входять. Є тільки згенеровані з них текстові події, які подаються моделям (див. [Події](#події)).

Класи `threat_stage`: `none`, `reconnaissance`, `credential_access`, `lateral_movement`, `data_exfiltration`, `denial_of_service`.

Коментарі в коді й повідомлення скриптів англійською.

## Структура

```
experiment/            основний експеримент
  common.py            класи, системна інструкція, питання для /v1/systemone, JSON-схема, ін'єкція і захист quote
  prepare_cicids.py    CIC-IDS2017 -> події (вікно 60 с на IP-джерело), розбиття dev/test
  prepare_cert.py      CERT r4.2 -> події «користувач-доба», розбиття dev/test за користувачами
  run_models.py        запуск однієї моделі на подіях (systemone або generative), повтори, ін'єкції
  baseline_ml.py       правила та Random Forest (навчання на dev)
  metrics.py           метрики (macro-F1 з ДІ, TPR/FPR, ECE, ROC, McNemar, ASR ін'єкцій), таблиці й рисунки
  select_variant.py    вибір варіанта інструкції за macro-F1 на dev
  hybrid.py            калібрування виходу моделі (+cal) і RF на ознаках + імовірностях моделі (rf+<m>)
  cascade.py           каскади Kev-4B + RF з порогами, обраними на dev
  run_all.ps1          перший прогін: усі моделі, базові методи, метрики
  run_v2.ps1           другий прогін: абляція інструкції, захист від ін'єкцій, гібриди
llama/
  models.ini           пресет моделей для llama-server (назви секцій = --model)
kev_finetune/          донавчання Kev-4B (LoRA) на новому розподілі train/calib/test
  prepare_cert_v2.py, prepare_cicids_v2.py   події з розподілом train/calib/test (v2)
  prepare_cert_v3.py, prepare_cicids_v3.py   v3: той самий test, більша calib
  make_kev_data.py, make_kev_data_v3.py      формат kev.train + перевірка неперетину частин
  make_pilot.py        пілотний набір з dev-частини experiment/
  query_serve.py       прогін набору через запущений kev.serve
  rf_v2.py, rf_v3.py   Random Forest на тих самих розподілах
  compare_v2.py        RF vs базова Kev-4B vs Kev-4B + LoRA (з калібруванням температури)
  bootstrap_v2.py      парний бутстреп різниці macro-F1
  combo_v2.py          вибір схеми окремо для CERT і CIC на calib
  run_v3.ps1           LoRA-навчання для кількох seed і оцінка
  prepare_cert_v41.py, prepare_cicids_v41.py, make_kev_data_v41.py   v4.1: виправлене правило міток CERT, CIC без адрес
  kev_v41_colab.ipynb  v4.1: LoRA-навчання (3 seed x 2 епохи) і вибір епохи й температури на val, Google Colab
  run_test_v41.ps1     v4.1: прогнози обраних моделей на test
  rf_v41.py, report_v41.py, bootstrap_v41.py   v4.1: RF, зведений звіт, довірчі інтервали різниць
  gb_v41.py, report_gb_v41.py                  v4.1: градієнтний бустинг і порівняння Kev / RF / бустинг
  eval/, results/      v4.1: вибір епохи, логіти на test і готові звіти (report_v41.txt, report_gb_v41.txt)
  lmdg_test/           зовнішня перевірка бічного переміщення на наборі LMDG
  winshim/             заглушки fcntl/resource, щоб kev.train працював на Windows
```

## Події

| Файл | Подій | Розбиття | Звідки |
|---|---|---|---|
| `experiment/data/cert_events.jsonl` | 360 | dev / test | `prepare_cert.py` |
| `experiment/data/cic_events.jsonl` | 341 | dev / test | `prepare_cicids.py` |
| `kev_finetune/data/{cert,cic}_events_v2.jsonl` | 1440 + 1413 | train / calib / test | `prepare_*_v2.py` |
| `kev_finetune/data/{cert,cic}_events_v3.jsonl` | 1358 + 1214 | train / calib (test береться з v2) | `prepare_*_v3.py` |
| `kev_finetune/data/{cert,cic}_events_v41.jsonl` | 1235 + 935 | train / val / test (CIC test береться з v2) | `prepare_*_v41.py` |
| `kev_finetune/data/events_v41_all.jsonl` | 2438 | train / val / test (1672 / 232 / 534) | `make_kev_data_v41.py`, вхід для RF і бустингу |

Кожен рядок є JSON з такими полями: `id`, `source` (`CERT-r4.2` або `CIC-IDS2017`), `label` (стадія), `orig_label` (мітка вихідного набору), `state` (текст, який отримує модель), `features` (числові ознаки для RF), `split`. Записи CERT також мають поля `user` та `insider`. Записи CIC у v2/v3 мають `window_start`. Із цими файлами крок 1 можна пропустити й одразу запускати моделі. Набори `kev_*.jsonl` для kev.train відтворює `make_kev_data*.py`.

Якщо заново згенерувати події з сирих наборів, CERT вийде байт у байт таким самим. У CIC збігаються `id`, `label` і `split`, але в кількох десятках вікон може змінитися порядок портів з однаковою кількістю потоків у рядку `Top destination ports`, а разом з ним і ознака `top_port`: pandas різних версій по-різному впорядковує рівні значення. Результати статті отримано саме на опублікованих файлах.

Події отримано з таких наборів:
- CIC-IDS2017 (Canadian Institute for Cybersecurity, UNB). Умови сайту дозволяють поширювати дані за умови посилання на набір і статтю: I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.
- CERT Insider Threat Test Dataset r4.2, ліцензія CC BY 4.0: Lindauer, B. (2020). Insider Threat Test Dataset. Carnegie Mellon University. https://doi.org/10.1184/R1/12841247.v1. Набір синтетичний, тому облікові записи й імена файлів не належать реальним людям.

## Залежності

- Python 3.10+ (перевірено на 3.13), `pip install -r requirements.txt`.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) з підтримкою `--models-preset` і `/v1/systemone` (з'явилася 02.10.2026, див. допис [New in llama.cpp: Decision Models](https://huggingface.co/blog/ggml-org/decision-models-in-llamacpp)). GGUF-файли моделей мають лежати в `./models/` поруч із `models.ini`.
- Для `kev_finetune/`: клон [jaredpalmer/kev](https://github.com/jaredpalmer/kev) з власним `.venv` (PyTorch із CUDA), базова модель [`Qwen/Qwen3.5-4B-Base`](https://huggingface.co/Qwen/Qwen3.5-4B-Base) і адаптер [`jaredpalmer/kev-4b`](https://huggingface.co/jaredpalmer/kev-4b) з Hugging Face. Перевірено на одній GPU з 16 ГБ.

### Версії, з якими отримано результати

- **llama.cpp:** перед прогонами статті (24–27.11.2026) вихідний код оновлено до збірки [b12675](https://github.com/ggml-org/llama.cpp/releases/tag/b12675) (коміт `c212d25`, 23.11.2026). Сам бінарний файл `llama-server` тих прогонів не зберігся, і його версію (`--version`) вже не встановити. Наступне оновлення відбулося 11.12.2026, тобто після прогонів.
- **Код kev для донавчання:** [jaredpalmer/kev](https://github.com/jaredpalmer/kev), коміт `556167b` (24.11.2026), Apache-2.0.

| Модель (секція `models.ini`) | Файл | Джерело | Ліцензія |
|---|---|---|---|
| `kev-4b` | `Kev-4B-Q8_0.gguf` | [ggml-org/Kev-4B-GGUF](https://huggingface.co/ggml-org/Kev-4B-GGUF) (GGUF моделі [jaredpalmer/kev-4b](https://huggingface.co/jaredpalmer/kev-4b), основа Qwen3.5-4B-Base) | Apache-2.0 |
| `kev-4b-bf16` | `Kev-4B-BF16.gguf` | [ggml-org/Kev-4B-GGUF](https://huggingface.co/ggml-org/Kev-4B-GGUF) | Apache-2.0 |
| `lev` | `lev-BF16.gguf` | [ggml-org/lev-GGUF](https://huggingface.co/ggml-org/lev-GGUF) | Apache-2.0 |
| `laya` | `Laya-BF16.gguf` | [ggml-org/Laya-GGUF](https://huggingface.co/ggml-org/Laya-GGUF) | Apache-2.0 |
| `julia-1` | `Julia-1-BF16.gguf` | [ggml-org/Julia-1-GGUF](https://huggingface.co/ggml-org/Julia-1-GGUF), завантажено 31.10.2026; файл у репозиторії з того часу оновлено (12.11.2026) і він на 96 байт відрізняється | Apache-2.0 |
| `gemma-4-12b` | `gemma-4-12b-it-UD-Q4_K_XL.gguf` | [unsloth/gemma-4-12b-it-GGUF](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) | [Gemma 4](https://ai.google.dev/gemma/docs/gemma_4_license) |
| `qwen3.5-4b` | `Qwen3.5-4B-BF16.gguf` | [unsloth/Qwen3.5-4B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF) (основа [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)): варіант з додатковим шаром MTP для спекулятивного декодування. У прогонах MTP не вмикався, у `models.ini` немає параметрів спекулятивного декодування | Apache-2.0 |

Файли Kev-4B звірено з [ggml-org/Kev-4B-GGUF](https://huggingface.co/ggml-org/Kev-4B-GGUF) за хешем. Qwen3.5-4B-BF16 збігається з файлом у вказаному репозиторії за SHA256. Розміри файлів lev, Laya і Gemma збігаються з файлами у вказаних репозиторіях до байта. Для донавчання взято адаптер [jaredpalmer/kev-4b](https://huggingface.co/jaredpalmer/kev-4b). Файл Kev-4B-Q8_0 можна завантажити й напряму: `llama-server -hf ggml-org/Kev-4B-GGUF:Q8_0`.

Приклади команд нижче написано для PowerShell; Python-скрипти працюють і в інших ОС.

## Порядок запуску

### 1. Дані

Завантажте CIC-IDS2017 (`GeneratedLabelledFlows.zip`, CSV з колонками Source IP і Timestamp; CSV з `MachineLearningCVE` не підходять) і CERT r4.2 (`r4.2.tar.bz2`, `answers.tar.bz2`). Шляхи передаються аргументами:

```powershell
cd experiment
python prepare_cicids.py --csv-dir <CIC-IDS2017>\TrafficLabelling --out data\cic_events.jsonl --per-class 80
python prepare_cert.py --root <cert>\r4.2 --answers <cert>\answers --out data\cert_events.jsonl --benign 200
```

Кожна подія містить текст `state` (вхід моделі), мітку `label`, числові ознаки `features` (для RF) і `split` (dev ≈ 20 % або test).

### 2. Сервер моделей

Покладіть `llama/models.ini` у папку llama.cpp і запустіть в окремому вікні:

```powershell
llama-server --models-preset models.ini --models-max 1 --port 9999
```

`--models-max 1` вивантажує попередню модель перед завантаженням наступної. Іншу адресу сервера можна передати в `run_models.py --url`.

### 3. Перший прогін

Пілот на 10 подіях (файли `results\pilot*.jsonl` метрики пропускають):

```powershell
python run_models.py --kind systemone --name kev-4b --model kev-4b --events data\cert_events.jsonl data\cic_events.jsonl --out results\pilot-kev.jsonl --limit 10
```

Повний прогін (усі моделі з 3 повторами або 1 повтором та ін'єкціями, правила і RF, метрики на dev і test):

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

Результат: `results\*.jsonl` і `report\` (`summary.csv`, `per_class.csv`, `injection.csv`, `latency.csv`, рисунки). Поріг `--tau` для test обирається за `report_dev\tau_sweep.csv`.

### 4. Другий прогін

```powershell
powershell -ExecutionPolicy Bypass -File run_v2.ps1              # додати -WithGemma для Gemma-4-12B
```

Скрипт копіює перший прогін у `baseline_v1\`, проганяє абляцію інструкції Kev-4B на dev (`report_ablation\`), обирає варіант (`results_v2\chosen_variant.txt`), запускає test без захисту і з захистом `quote`, будує гібриди та RF без `src_internal`, рахує метрики (`report_v2\`).

Варіанти інструкції в `run_models.py`: `--prompt p0` (без інструкції), `p1` (базова), `p2` (базова + індикатори під формат телеметрії), `p3` (лише роль); `--criteria rich` додає детальні описи класів у питання; `--state-mode messages` передає інструкцію і телеметрію як повідомлення чату.

Каскади на готових результатах:

```powershell
python cascade.py --kev results_v2\kev-4b-v2.jsonl --rf results_v2\random-forest.jsonl --out report_cascade
```

### 5. Донавчання Kev-4B (необов'язково)

Усі команди запускаються з `kev_finetune\`. Розподіл v2 (train/calib/test 60/15/25 %; CERT за користувачами, CIC за часом):

```powershell
cd kev_finetune
python prepare_cert_v2.py --root <cert>\r4.2 --answers <cert>\answers --out data\cert_events_v2.jsonl
python prepare_cicids_v2.py --csv-dir <CIC-IDS2017>\TrafficLabelling --out data\cic_events_v2.jsonl
python make_kev_data.py      # data\kev_{train,calib,test}.jsonl
python rf_v2.py
```

Навчання та оцінка через kev (з папки клону kev):

```powershell
$env:PYTHONPATH = "<repo>\kev_finetune\winshim"
.venv\Scripts\python.exe -m kev.train --device cuda --data <repo>\kev_finetune\data\kev_train.jsonl `
  --base Qwen/Qwen3.5-4B-Base --init_from jaredpalmer/kev-4b --lr 2e-5 --batch 1 --accum 8 `
  --dtype bf16 --weights_dtype bf16 --checkpointing 1 --epochs 1 --out <repo>\kev_finetune\runs\v2-e1
.venv\Scripts\python.exe -m kev.benchmark --device cuda --run <repo>\kev_finetune\runs\v2-e1 `
  --data <repo>\kev_finetune\data\kev_test.jsonl --out <repo>\kev_finetune\eval\v2-e1-test
```

Аналогічно для `kev_calib.jsonl` (`eval\v2-e1-calib`) і наступних епох (`--init_from` попереднього чекпойнта). Базову модель з довгою інструкцією, яка не вміщається в обмеження `kev.benchmark`, можна оцінити через `kev.serve` і `query_serve.py`. Далі:

```powershell
python compare_v2.py
python bootstrap_v2.py
python combo_v2.py
```

Розподіл v3 (той самий test, більша calib) і кілька seed:

```powershell
python prepare_cert_v3.py --root <cert>\r4.2 --answers <cert>\answers --out data\cert_events_v3.jsonl --hard-frac 0.7
python prepare_cicids_v3.py --csv-dir <CIC-IDS2017>\TrafficLabelling --out data\cic_events_v3.jsonl
python make_kev_data_v3.py   # data\kev3_{train,calib,test}.jsonl
python rf_v3.py 42
powershell -ExecutionPolicy Bypass -File run_v3.ps1 -KevDir <клон kev> -Seeds 1,2,3
```

### 6. Версія v4.1

Відмінності від v2/v3: `data_exfiltration` у CERT ставиться лише дням, для яких у файлі відповідей є подія USB (`device`), а решту днів сценаріїв 1 і 2 з відповідей виключено; у CERT додано рядок про звичність USB; у CIC прибрано адресу джерела й точні копії вікон. Тому числа v2/v3 і v4.1 порівнювати не можна.

Таблицю результатів можна відтворити без GPU, бо логіти донавчених моделей на test є в репозиторії (`eval/v41-s*-e2-test/predictions.jsonl`, залишено лише `id` і логіти `threat_stage`):

```powershell
cd kev_finetune
python make_kev_data_v41.py   # data\kev41_{train,val,test}.jsonl (1672/232/534) і data\events_v41_all.jsonl для RF
python rf_v41.py              # RF, seed 1-5
python report_v41.py          # results\report_v41.txt
python bootstrap_v41.py       # інтервали для хибних тривог, пропущених атак і ECE
python gb_v41.py              # градієнтний бустинг, seed 1-3
python report_gb_v41.py       # results\report_gb_v41.txt: Kev, RF і бустинг, парний бутстреп різниць
```

Градієнтний бустинг (`HistGradientBoostingClassifier` зі scikit-learn) отримує ті самі ознаки й поділ, що й RF: окрема модель для кожного джерела, навчання лише на train. Параметри для кожного джерела й seed обираються з сітки з 32 варіантів за NLL на val, test для вибору не використовується. `report_gb_v41.py` бере метрики й завантаження з `report_v41.py`, тому спершу треба запустити `rf_v41.py`.

Повний цикл:

1. Події: `prepare_cert_v41.py --root ... --answers ... --out data\cert_events_v41.jsonl` і `prepare_cicids_v41.py --csv-dir ... --out data\cic_events_v41.jsonl`, далі `make_kev_data_v41.py`.
2. Навчання: покладіть на Google Drive теку `kev_colab_v4_1` з `kev_src.zip` (архів вмісту клону jaredpalmer/kev) і `data\kev41_*.jsonl`, запустіть `kev_v41_colab.ipynb` на GPU A100. Епоху й температуру обрано на val, test для вибору не використовується.
3. Скопіюйте `runs` та `eval` з Drive у `kev_finetune`, приберіть опубліковані теки `eval\v41-s*-e2-test` і запустіть `pwsh -File run_test_v41.ps1 -KevDir <клон kev>`.

### 7. Зовнішня перевірка на LMDG

Набір LMDG у репозиторій не входить. Тут є тільки список хостів (`hosts.txt`) і зведені звіти. LMDG поширюється за ліцензією Open Government Licence – Canada: Mabrouk A., Hatem M., Mamun M., Saad S. LMDG: advancing lateral movement detection through high-fidelity dataset generation. National Research Council Canada, 2025. https://doi.org/10.4224/40003589. Супровідна стаття: https://doi.org/10.48550/arXiv.2508.02942. Потрібні Windows, PowerShell 7, 7-Zip і `pip install pyyaml`. У теку, на яку вказує `LMDG_DIR`, покладіть `Hosts_Logs.7z`, а `attack_schedule.yaml` авторів LMDG покладіть у `kev_finetune\lmdg_test`.

```powershell
$env:LMDG_DIR = "<тека LMDG>"; $env:SEVENZIP = "C:\Program Files\7-Zip\7z.exe"
cd kev_finetune\lmdg_test
Get-Content hosts.txt | ForEach-Object { python extract_windows.py $_ }
.\evtx_to_json.ps1
python build_events.py
.\run_kev_lmdg.ps1 -KevDir <клон kev>
python report_lmdg.py
python extra_lmdg.py
```

Результат у `report_lmdg_20261222.txt`: жодна з трьох донавчених моделей не знайшла за журналом вихідного комп'ютера жодного з 29 переходів. Просте правило «WinRM або wmic.exe» складено після перегляду цих даних, тому його оцінка завищена. RF не застосовано, бо в журналах немає його ознак.

## Зауваження

- Системна інструкція в `common.py` зафіксована до запуску на test; усі налаштування (варіант інструкції, пороги, гібриди) обираються лише на dev або calib.
- Донавчену модель слід оцінювати лише на test з `kev_finetune` тієї самої версії (v2/v3 або v4.1): train цього розподілу перетинається з test основного експерименту.
- Перервані запуски `run_models.py` і `run_v3.ps1` продовжуються з місця зупинки.

## Ліцензія

Код поширюється за ліцензією MIT (див. `LICENSE`). Події, похідні від CIC-IDS2017, CERT r4.2 і LMDG, підпадають під умови цих наборів (див. [Події](#події) і розділ про LMDG).
