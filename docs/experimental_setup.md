# Experimental Setup

This document describes the datasets, evaluation protocols, training configuration, prompts and tokenizer baselines used in the STELLA experiments. The [ablation study](ablation_study.md) and the [on-device compatibility study](on_device_compatibility.md) are documented separately.

## Evaluation principles

We use publicly available and widely used HAR datasets. Since prior HAR benchmarks commonly use dataset-specific evaluation protocols, we follow the preprocessing and split settings of the corresponding prior work for each dataset. Results should therefore be interpreted as within-dataset comparisons under the same protocol as the cited baselines, not as a single unified cross-dataset split policy.

For all datasets:

- Train/validation/test separation is performed before model fitting and evaluation.
- Normalisation statistics are computed only from the training data and then applied to validation and test data.
- Validation and test samples are not used for training, hyperparameter selection, retrieval-memory construction or personalisation.
- The split is applied at the recording, subject, trial or temporal-segment level specified by the protocol, and sliding windows are then generated separately within each split. Overlapping windows therefore never cross train/validation/test boundaries.
- No experiment uses random window-level splitting across the full set of overlapping windows.

Split units: HHAR and MHEALTH use subject-independent leave-one-subject-out (LOSO) evaluation; PAMAP2 and USC-HAD use subject-independent held-out-subject evaluation; GOTOV uses subject-independent held-out-user validation and test splits; Opportunity uses trial- or recording-file-level splits depending on the task; SKODA uses a chronological recording-level split.

## Datasets

| Dataset | Channels | Classes | Windowing | Split | Protocol follows |
|---|---|---|---|---|---|
| HHAR | 6 (smartwatch) | 6 | 2 s, 50% overlap | LOSO | Haresamudram et al. (2023) |
| PAMAP2 | 27 | 12 | 500 samples (5 s), step 100 (1 s) | subject 4 held out | Jeyakumar et al. (2019) |
| MHEALTH | 21 | 12 | 200 samples (4 s), step 50 (1 s) | LOSO | Suh et al. (2022) |
| GOTOV | 9 | 16 | 24 samples, 50% overlap | 3 test users, 3 validation users | Ahmad et al. (2023) |
| SKODA | 60 | 10 | 24 samples, 50% overlap | chronological 80% / 10% / 10% | Ahmad et al. (2023) |
| USC-HAD | 6 | 12 | 1 s, 50% overlap | subjects 13 and 14 held out | Khaertdinov et al. (2021) |
| Opportunity | 5 IMUs | 17 gestures; locomotion | gestures: 256 steps at 30 Hz; locomotion: 5 s, 1 s overlap | Trial 4 (gestures); 4 recording files (locomotion) | Jeyakumar et al. (2019); Li et al. (2021) |

`scripts/dataloader.py` provides loaders for HHAR, PAMAP2, MHEALTH and USC-HAD.

### HHAR (Stisen et al., 2015)

HHAR primarily contains locomotion-style activities such as walking, sitting, standing, and going up and down stairs, recorded with smartphones and smartwatches. Following Haresamudram et al. (2023), we use only the wrist-worn sensor data (6 channels). Windows are 2 seconds long with 50% overlap. Evaluation is leave-one-subject-out; data preparation and splits follow Haresamudram et al. (2023). Because the protocol is subject-disjoint, data from the held-out subject is not used for training or validation.

### PAMAP2 (Reiss and Stricker, 2012)

The dataset originally contains 52 channels, including heart rate and full IMU streams. Following Jeyakumar et al. (2019), we retain the three IMUs on the wrist, ankle and chest, and use the accelerometer, gyroscope and magnetometer of each, giving 27 channels. We use the 12 protocol-defined activities recorded from 9 subjects; besides locomotion, these include daily-living activities such as ironing and vacuum cleaning. The IMU data is sampled at 100 Hz, and we apply sliding windows of 500 samples (5 seconds) with a step of 100 samples (1 second). Following the split of Jeyakumar et al. (2019), subject 4 is the test set and the remaining subjects are used for training, so the test set is subject-disjoint from the training data.

### MHEALTH (Banos et al., 2014)

MHEALTH is sampled at 50 Hz, contains 21 channels and covers 12 activities, including exercise activities such as jogging and cycling in addition to locomotion. Following Suh et al. (2022), we use sliding windows of 200 samples (4 seconds) with a step of 50 samples (1 second). Evaluation is leave-one-subject-out; data preparation and splits follow Suh et al. (2022). In each fold, data from the held-out subject is used only for testing, while the remaining subjects are used for training and validation.

### GOTOV (Paraschiakos et al., 2020)

GOTOV contains 9 sensor channels from three body positions, recorded from 35 older adults (aged over 61) performing 16 activities. It includes the same activity at different paces (slow, normal and fast walking) and with different equipment (sitting on a sofa, a chair or a couch). Six participants are excluded because of missing sensor data. Following Ahmad et al. (2023), data from 3 users is used for testing and from 3 users for validation (each group two males and one female); the remaining users are used for training. Windows of 24 samples with 50% overlap are created within each split, keeping training, validation and test users disjoint.

### SKODA (Stiefmeier et al., 2008)

SKODA contains recordings of 10 assembly-line activities performed by car-manufacturing workers, captured by 60 sensor channels on the right-hand side of the body. Following Ahmad et al. (2023), the recording is split chronologically: the first 80% for training, the next 10% for validation and the last 10% for testing. Windows of 24 samples with 50% overlap are created separately within each split, so overlapping windows do not cross split boundaries.

### USC-HAD (Zhang and Sawchuk, 2012)

USC-HAD contains three-axis accelerometer and gyroscope signals (6 channels per time step) from 14 subjects performing 12 basic activities such as walking in different directions, running and jumping. Following Khaertdinov et al. (2021), the data is segmented into 1-second windows with 50% overlap. Subjects 13 and 14 are reserved for testing and the remaining subjects are used for training, so the test set is subject-disjoint from the training data.

### Opportunity (Roggen et al., 2010)

Opportunity consists of four trials with body-worn, object-mounted and ambient sensors. Following Jeyakumar et al. (2019) and Li et al. (2021), we use only the five body-worn IMUs on the left lower arm (LLA), left upper arm (LUA), right lower arm (RLA), right upper arm (RUA) and back torso; each records accelerometer, gyroscope and magnetometer signals. Annotations exist at two levels: high-level locomotion states (sitting, standing, walking, lying and random movement) and 17 low-level gestures describing fine-grained manipulation, such as opening and closing doors, shelves and drawers, or drinking tea.

- **Gestures** follow Jeyakumar et al. (2019): samples with null labels are discarded, Trials 1–3 are used for training and Trial 4 for testing, and the data is resampled to 30 Hz and segmented into windows of 256 time steps.
- **Locomotion** follows Li et al. (2021): 20 recording files form the training split and the remaining four files the test split; the original sampling rate is retained and the streams are segmented into 5-second windows with 1-second overlap.

For both tasks, windowing is performed after the trial or recording-file split, so windows do not cross split boundaries.

## Training configuration

Unless otherwise stated, all models use:

| Setting | Value |
|---|---|
| LLM | GPT-2, frozen |
| Sensor tokens | N = 16 |
| Projector | two-layer MLP into the LLM embedding space |
| Objective | language-model classification (cross-entropy on the label tokens) |
| Optimiser | AdamW, learning rate 5 × 10⁻⁴, weight decay 10⁻⁴ |
| Batch size | 16 |
| Dropout | 0.1 |
| Epochs | 40, with 2 warm-up epochs and cosine learning-rate decay |
| Early stopping | patience 6 |

Only the sensor tokenizer and projector are trained.

## Prompts

STELLA uses two prompt templates, one for standard (non-personalised) inference and one for personalised inference, where retrieved context examples are prepended to the LLM input. The same templates are used across all seven datasets without dataset-specific tuning, which isolates performance differences from prompt engineering.

**Standard inference.** The sensor tokens are followed by a short instruction:

```
Classify the activity from the sensor window.
Answer:
```

**Personalised inference.** In the on-device personalisation setting, the top-k retrieved context examples are inserted before the query sensor tokens, and the prompt references them:

```
The following are labeled sensor examples. Using them as reference, classify the current sensor window.
Answer:
```

## Tokenizer baselines

The tokenizer comparison isolates the effect of the sensor tokenizer from changes in the downstream LLM, token budget or training procedure, so every tokenizer variant is evaluated inside the same STELLA pipeline. Each encoder receives the same preprocessed sensor windows, outputs N = 16 latent sensor tokens, and is followed by the same two-layer MLP projector into the embedding space of a frozen GPT-2. Only the sensor tokenizer and projector are trained, with the language-model classification objective, optimiser, learning rate, batch size, dropout, number of epochs and evaluation protocol shared across variants (see [Training configuration](#training-configuration)).

| Variant | Encoder configuration |
|---|---|
| STELLA tower | multi-scale RepMixer tower, dims (96, 192, 384), depths (2, 4, 6) |
| PatchTST | patch embedding + Transformer, d = 384, 8 heads, 3 layers, patch length 16 |
| Chronos-style | mean-scale normalisation + patch Transformer, d = 384, 8 heads, 3 layers, patch length 16 |
| TimesNet | FFT-based period detection with 3 periods and 2 Inception-style layers |
| iTransformer | inverted channel-as-token Transformer, d = 384, 8 heads, 3 layers, temporal pool size 64 |
| TSMixer | alternating temporal and channel MLP mixing, d = 384, 4 layers, temporal pool size 64 |
| TimeMixer | multi-scale decomposable MLP mixing, d = 384, 4 scales, 3 layers |

All variants are reimplemented and share the frozen GPT-2 backend, the projector and the token budget. Parameter counts of the comparison refer to the sensor tokenizer only, since the projector and GPT-2 are identical across variants.

For Chronos, we do not compare against the released Chronos checkpoint sizes. Instead, we use a Chronos-style patch Transformer encoder with the same hidden dimension, token budget and downstream LLM pipeline as the other baselines, which avoids confounding the comparison with differences in pretrained checkpoint size or external pretraining data. The comparison is therefore a controlled comparison of tokenizer architectures under a matched STELLA-style LLM classification pipeline, not a comparison against every publicly released Chronos model. Since GPT-2 is frozen and shared, differences in accuracy and encoder latency mainly reflect the sensor-tokenisation architecture.
