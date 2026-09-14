# Stella-HAR

STELLA recognises human activities from wearable sensor data with a pretrained language model. The sensor tower turns a sensor window into 16 tokens. An MLP projects these tokens into the embedding space of a causal LLM (GPT-2 by default), and the LLM classifies the window by scoring the text of every activity label after a prompt:

```
[16 sensor tokens] Classify the physical activity from the sensor window.\nAnswer: walking
```

Training minimises the cross-entropy of the label tokens. The LLM is frozen by default, so only the tower and projector are trained (about 14 M parameters with GPT-2). At inference, the label with the lowest negative log-likelihood is the prediction.

## Documentation

- [Experimental setup](docs/experimental_setup.md): datasets, split protocols, training configuration, prompts and tokenizer baselines.
- [Ablation study](docs/ablation_study.md): multi-scale fusion, encoder design and depth, LLM freezing, label text, LLM backbone, scoring head and prompt.
- [On-device compatibility study](docs/on_device_compatibility.md): compute, latency, memory, quantisation, token count, window length, sampling rate, and real-time deployment on server, Jetson and smartphone hardware.

## Code

| File | Contents |
|---|---|
| `scripts/model.py` | sensor tower, projector, `StellaModel` (wrapper around the LLM), `build_model` |
| `scripts/dataloader.py` | readers for HHAR, PAMAP2, MHEALTH and USC-HAD, windowing, subject splits, prompt batches |
| `scripts/train.py` | cross-validated training and evaluation |
| `scripts/inference.py` | label scoring, evaluation, latency benchmark, evaluation of a saved checkpoint |
| `scripts/utils.py` | seeding, normalisation, augmentation, metrics, result files |

## Setup

```bash
pip install torch transformers numpy pandas scipy scikit-learn
pip install bitsandbytes accelerate   # only for --load_in_4bit
```

Tested with Python 3.11, PyTorch 2.10 and Transformers 5.2.

## Datasets

| `--dataset` | Download | `--root` contains |
|---|---|---|
| `hhar` | [UCI HHAR](https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition) | `Watch_accelerometer.csv`, `Watch_gyroscope.csv` |
| `pamap2` | [UCI PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) | `subject101.dat` … `subject109.dat` (the `Protocol` folder) |
| `mhealth` | [UCI MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth+dataset) | `mHealth_subject1.log` … `mHealth_subject10.log` |
| `uschad` | [USC-HAD](https://sipi.usc.edu/had/) | `Subject1/` … `Subject14/` with `a<activity>t<trial>.mat` files |

Channels, classes, windowing and split protocols are described in the [experimental setup](docs/experimental_setup.md).

## Training

```bash
python scripts/train.py --dataset hhar    --root data/hhar --protocol kfold --k_folds 9
python scripts/train.py --dataset pamap2  --root data/PAMAP2_Dataset/Protocol
python scripts/train.py --dataset mhealth --root data/MHEALTHDATASET
python scripts/train.py --dataset uschad  --root data/USC-HAD --protocol holdout --label_style names --no_freeze_llm
```

Settings that differ between datasets (`PRESETS` in `scripts/train.py`); every one can be overridden on the command line:

| | hhar | pamap2 | mhealth | uschad |
|---|---|---|---|---|
| `--protocol` | `kfold` (5 folds) | `loso` | `loso` | `uschad_5fold` |
| `--win` / `--stride` (samples) | 200 / 100 | 200 / 50 | 200 / 50 | 500 / 250 |
| `--epochs` | 40 | 13 | 40 | 35 |
| `--lr` | 5e-4 | 5e-4 | 5e-4 | 2e-4 |
| `--dropout` | 0.1 | 0.1 | 0.1 | 0.3 |
| `--precision` | fp16 | fp16 | bf16 | fp16 |
| `--label_style` | names | names | names | class_id |
| `--score_reduction` | sum | sum | sum | mean |
| `--prompt` | "Classify the physical activity …" | same | same | "Classify the activity …" |

All datasets share: GPT-2, frozen LLM, batch size 16, AdamW with weight decay 1e-4, 2 warm-up epochs followed by cosine decay, label smoothing 0.1, gradient clipping at 1.0 and seed 42. Fine-tuning the LLM (`--no_freeze_llm`) switches fp16 training to fp32.

Protocols:
- `loso` leaves one subject out per fold.
- `kfold` shuffles the subjects with the seed and deals them into `--k_folds` test groups.
- `holdout` tests `--test_subjects` (USC-HAD default: 13 14).
- `uschad_5fold` tests subjects 13 and 14 in fold 1, and four random disjoint pairs of subjects 1–12 in folds 2–5.

`--folds 1 2` runs only the listed folds, for example to spread a LOSO run over several GPUs.

Results are written to `results/<dataset>/`:
- `<dataset>_<protocol>_<time>_report.txt`: arguments, mean ± std over folds, model size and latency, per-fold results and per-class F1.
- `…_results.json`: all results, including confusion matrices and per-epoch logs.
- `…_fold<k>.pt`: the tower and projector weights of each fold (plus the LLM if it was fine-tuned) and the normalisation statistics.

The report and JSON file are rewritten after every fold.

## Inference

```bash
python scripts/inference.py --checkpoint results/mhealth/mhealth_loso_<time>_fold1.pt
```

This evaluates a fold checkpoint on that fold's test subjects; `--subjects` and `--root` select other data. From Python:

```python
import sys
sys.path.insert(0, "scripts")
from inference import load_checkpoint, predict

model, prompts, ckpt = load_checkpoint("results/mhealth/mhealth_loso_<time>_fold1.pt", device="cuda")
# x: float tensor [batch, win, channels], standardised as (x - ckpt["mu"]) / ckpt["sig"]
classes = predict(model, x.cuda(), prompts, ckpt["args"]["score_reduction"])
```

## Implementation notes

- Windows are cut inside each recording, so no window spans two activities. For PAMAP2 and MHEALTH, a recording is all samples of one activity of one subject.
- Channels are standardised with the mean and standard deviation of the training subjects of each fold.
- The model is evaluated on the test subjects after every epoch. With `--select_epoch best` (the default), the reported metrics come from the epoch with the highest test accuracy; `--select_epoch last` reports the final epoch instead.
- Fold *k* is seeded with `seed + k`. GPU kernels are not fully deterministic, so repeated runs can differ slightly.
