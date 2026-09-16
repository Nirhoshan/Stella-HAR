# On-Device Compatibility Study

This study characterises the computational footprint, inference latency, memory requirements and deployment constraints of STELLA to establish its viability for real-time, on-device HAR.

## Setup

**Datasets.** All experiments use two datasets with contrasting characteristics: MHEALTH (21 channels, 50 Hz, 4-second windows) and USC-HAD (6 channels, 100 Hz, 5-second windows). The pairing spans the extremes of practical wearable deployments: a rich multi-placement inertial suite versus a minimal single-IMU platform. MHEALTH use a 5-fold held-out evaluation protocol while USC-HAD use LOSO protocol. Dataset details are in the [experimental setup](experimental_setup.md).

**Timing.** Unless stated otherwise, latency is the median (p50) of 200 isolated benchmark iterations preceded by 50 warm-up rounds, measured with CUDA events on GPU and high-resolution wall-clock time on CPU.

**Inference latency** is the time from receiving a raw sensor window to producing a classification label. It covers sensor encoding and all C LLM scoring passes, where C is the number of candidate activity labels.

**Inference budget.** In a streaming deployment, the sliding stride determines how often a new window arrives, and each inference must finish before the next window is ready. The inference budget is therefore the stride duration: 1,000 ms for MHEALTH (50-sample stride at 50 Hz) and 2,500 ms for USC-HAD (250-sample stride at 100 Hz).

**Real-time criterion.** A system is real-time feasible if its inference latency is below 50% of the budget (its duty cycle), leaving headroom for sensor I/O and application overhead. This corresponds to latency limits of 500 ms for MHEALTH and 1,250 ms for USC-HAD.

## Computational profile

The architecture is identical for both datasets; only the input dimension differs. STELLA has 138.78 M parameters, of which 89.7% are in the frozen GPT-2 backbone. The trainable part, the sensor encoder plus the MLP projector, totals 14.34 M parameters (10.3%), so gradient computation is confined to the lightweight sensor front-end.

GFLOPs are for a single forward pass through each component; a complete classification needs one LLM pass per candidate label.

| Component | Params | Share | GFLOPs (single pass) | FP32 size |
|---|---|---|---|---|
| Sensor encoder | 12.57 M | 9.1% | 0.12 | 50.3 MB |
| MLP projector | 1.77 M | 1.3% | < 0.01 | 7.1 MB |
| GPT-2 (frozen) | 117 M | 89.7% | 7.42 | 497.8 MB |
| **Total** | **138.78 M** | **100%** | **7.54** | **555.2 MB** |

The encoder contributes 1.6% of the per-pass GFLOPs (0.12 of 7.54), so the LLM dominates the computation regardless of sensor configuration. For MHEALTH, C = 12, so one prediction costs C × 7.42 + 0.12 ≈ 89.2 GFLOPs: the encoder runs once and the LLM once per candidate label.

Encoder FLOPs differ by 50% between the datasets (0.12 vs. 0.18 GFLOPs) because of USC-HAD's longer 500-sample windows. Total inference FLOPs are nevertheless virtually identical (89.10 vs. 89.16 GFLOPs), because the encoder accounts for only 0.13–0.20% of the total. The LLM cost of 88.98 GFLOPs does not depend on channel count or window length, as the LLM always processes the same 16-token compressed representation.

A MHEALTH window holds 4,200 scalar values (200 × 21) and is compressed to 16 tokens, a 262.5× reduction relative to naive per-scalar tokenisation. A USC-HAD window holds 3,000 values (500 × 6), compressed to the same 16 tokens, a 187.5× reduction.

## Inference latency

Median of 200 runs, batch size 1, FP32. The sensor tokenizer column is the encoder sub-component of the inference latency. The budget is the inference latency as a percentage of the prediction stride.

| Dataset | Device | Config | Sensor tokenizer (ms) | Inference latency (ms) | Budget (%) |
|---|---|---|---|---|---|
| MHEALTH | RTX 4090 | GPU FP32 | 1.62 | 9.73 | 0.97 |
| MHEALTH | x86 server | CPU, 16 threads | 4.05 | 206.4 | 20.6 |
| MHEALTH | x86 server | CPU, 4 threads | 4.01 | 247.8 | 24.8 |
| MHEALTH | x86 server | CPU, 1 thread | 6.84 | 852.2 | 85.2 |
| USC-HAD | RTX 4090 | GPU FP32 | 1.53 | 9.74 | 0.39 |
| USC-HAD | x86 server | CPU, 16 threads | 5.16 | 180.3 | 7.2 |
| USC-HAD | x86 server | CPU, 4 threads | 5.26 | 225.2 | 9.0 |
| USC-HAD | x86 server | CPU, 1 thread | 7.86 | 774.7 | 31.0 |

Inference latency is almost the same for the two sensor configurations. On GPU, MHEALTH and USC-HAD differ by 0.01 ms (9.73 vs. 9.74 ms) despite USC-HAD's 2.5× longer input window. On CPU with 4 threads, USC-HAD is marginally faster than MHEALTH (225.2 vs. 247.8 ms), because the 3.5× reduction in channel count more than compensates for the 2.5× increase in temporal samples in the early depthwise encoder stages. End-to-end latency is thus governed by the LLM processing 16 fixed tokens, not by raw sensor volume, channel count or sampling rate.

Two further observations hold for both datasets. First, the LLM dominates CPU cost: the encoder contributes only 1.6–2.3% of inference latency at 4 threads (4.01 of 247.8 ms for MHEALTH; 5.26 of 225.2 ms for USC-HAD). Second, USC-HAD's longer 2.5-second stride substantially relaxes the real-time constraint: single-thread CPU inference (774.7 ms, 31.0% of the budget) is feasible, whereas on MHEALTH it is not (852.2 ms, 85.2% of the budget).

## Memory requirements

Peak GPU VRAM during a full C-candidate batched prediction is 749.9 MB on MHEALTH and 788.3 MB on USC-HAD. The 38 MB difference comes from the larger intermediate activations of USC-HAD's 500-sample windows. Both fit within the 1 GB of VRAM available on entry-level mobile GPUs (Adreno 619 and above).

CPU-only deployment requires at least 4 GB of total device RAM on both datasets. The inference process uses about 1.7 GB: model weights 555 MB, PyTorch runtime ≈ 900 MB and inference activations ≈ 183–221 MB.

## Precision and quantisation

We evaluate two compression strategies: full-model compression, which quantises all layers including the GPT-2 embedding table, and LLM-only compression, which quantises only the transformer block weights while keeping the embedding table and sensor encoder in FP32.

| Strategy | Scheme | Size (MB) | CPU 4T p50 (ms) | GPU p50 (ms) | MHEALTH Acc. (%) | MHEALTH F1 (%) | USC-HAD Acc. (%) | USC-HAD F1 (%) |
|---|---|---|---|---|---|---|---|---|
| Full model | FP32 (baseline) | 555.2 | 247.8 | 9.73 | 96.68 | 96.22 | 86.92 | 81.01 |
| Full model | FP16 | 277.7 | 2,146 † | 6.30 | 96.68 | 96.22 | 86.60 | 80.92 |
| Full model | INT8 | 152.3 | 184.3 | 4.14 | 40.13 | 27.08 | 86.74 | 80.75 |
| LLM only ‡ | INT8 | 300.8 | 252.2 | 8.91 | 96.58 | 96.48 | 86.59 | 80.68 |
| LLM only ‡ | INT4 | 263.3 | 237.8 | 6.34 | 96.52 | 96.41 | 85.93 | 78.02 |

† FP16 on x86 CPU is emulated through FP32 upcasting and is not representative of ARM CPUs with native FP16 arithmetic.
‡ LLM-only schemes quantise the GPT-2 transformer block weights only; the embedding table and sensor encoder remain in FP32.

**Full-model FP16** halves the model size to 277.7 MB and gives a 35.3% GPU speedup (6.30 ms) with no accuracy loss on either dataset. On x86 CPU it is unusable because the hardware lacks FP16 arithmetic; ARM processors with native FP16 support are not affected.

**Full-model INT8** gives the most compact checkpoint (152.3 MB) and the fastest CPU inference (184.3 ms), but its accuracy is strongly dataset-dependent: fully preserved on USC-HAD, it drops to 40.13% on MHEALTH. The divergence comes from the sensitivity of NLL-based label scoring to quantisation-induced perturbations in the embedding table. On MHEALTH, where the model achieves near-perfect discrimination, inter-class NLL margins are narrow, and quantising the embedding table distorts token log-probabilities enough to corrupt the label ordering. On USC-HAD, where activities are harder to distinguish and NLL margins are wider, the same perturbation stays below the decision boundary.

**LLM-only compression** (Hugging Face) avoids quantising the embedding table and recovers accuracy on both datasets.
- **INT8 LLM-only** lowers accuracy by 0.10 points on MHEALTH (96.58%) and 0.33 points on USC-HAD (86.59%). Its size (300.8 MB) exceeds FP16 because the unquantised embedding table (≈ 154 MB) dominates the footprint. It runs in 8.91 ms on GPU and 252.2 ms on CPU, marginally slower than FP32 (247.8 ms) because of dequantisation overhead at transformer-block boundaries.
- **INT4 LLM-only** is the smallest accuracy-preserving checkpoint at 263.3 MB, 5.2% smaller than FP16 and 52.6% smaller than FP32, and matches FP16 GPU speed (6.34 ms, 34.8% faster than FP32). On CPU it takes 237.8 ms, a 4.0% improvement over FP32; the modest gain reflects that compute, not weight loading, is the bottleneck at this sequence length. Accuracy drops by 0.16 points on MHEALTH (96.52%) and 0.99 points on USC-HAD (85.93%).

**Recommendations.** For GPU deployment, INT4 LLM-only is preferable to FP16: equivalent latency (6.34 vs. 6.30 ms), less memory (263 vs. 278 MB) and less than 0.2 points accuracy loss on MHEALTH. For CPU deployment, FP32 remains the safe default; INT4 LLM-only is a viable alternative where storage matters, with a modest 4.0% latency improvement. Full-model INT8 is appropriate only for datasets where the model operates below ≈ 90% accuracy and NLL margins are correspondingly wide.

## Real-time deployment feasibility

STELLA in FP32 with batch size 1, across three deployment tiers. The budget is the inference latency as a percentage of the prediction stride (1,000 ms for MHEALTH; 2,500 ms for USC-HAD).

| Tier | Device | Cores / accelerator | RAM | Runtime | Latency p50 (ms) | Budget MHEALTH / USC-HAD | Real-time MHEALTH / USC-HAD |
|---|---|---|---|---|---|---|---|
| Server | RTX 4090 (GPU) | 16,384 CUDA cores | 24 GB VRAM | PyTorch CUDA | 9.73 | 0.97% / 0.39% | ✓ / ✓ |
| Server | x86-64 server | 16 × x86-64 | 134 GB | PyTorch CPU | 206.4 | 20.6% / 8.3% | ✓ / ✓ |
| Server | x86-64 server | 4 × x86-64 | 134 GB | PyTorch CPU | 247.8 | 24.8% / 9.9% | ✓ / ✓ |
| Edge AI | Jetson Xavier NX | 384-core Volta GPU | 8 GB | TensorRT | 35.2 | 3.52% / 1.4% | ✓ / ✓ |
| Smartphone | Samsung S23 Ultra | 8-core Snapdragon 8 Gen 2 | 12 GB | ONNX CPU EP | 377.8 | 37.8% / 15.1% | ✓ / ✓ |
| Smartphone | Samsung S23 Ultra | Adreno 740 GPU | 12 GB | ONNX NNAPI EP | 41.7 | 4.17% / 1.67% | ✓ / ✓ |

Real-time operation is assessed through the duty cycle, the ratio of inference latency to the prediction stride. STELLA stays below the 50% threshold on every hardware target, typically by a wide margin. On the RTX 4090, inference completes in 9.73 ms (a duty cycle under 1% on both datasets), and CPU-only server execution stays well within budget, with the 16- and 4-core configurations at 206.4 ms and 247.8 ms (at most 24.8% of the tighter MHEALTH stride).

Feasibility extends beyond server hardware. The Jetson Xavier NX runs at 35.2 ms under TensorRT. On the Samsung S23 Ultra, the ONNX CPU path takes 377.8 ms and the NNAPI GPU path 41.7 ms. Taking the S23 Ultra CPU result as a conservative mobile baseline, the duty cycle is 37.78% for MHEALTH and 15.11% for USC-HAD; the GPU path lowers it to 4.17% and 1.67%.

STELLA is therefore not restricted to offline or cloud-hosted inference: it runs in real time on commodity mobile hardware without a server GPU, with substantial headroom for sensor acquisition, preprocessing, OS scheduling and application logic. Because each sensor window is translated into a small fixed set of latent tokens before LLM inference, latency stays predictable and on-device, privacy-preserving HAR becomes possible.

### Minimum deployment specification

- **Storage.** The FP32 checkpoint is about 555 MB, so reserve at least 600 MB for the model weights, plus space for the runtime, tokenizer files and application code.
- **Real-time deployment.** A modern 4-core CPU or mobile SoC, at least 4 GB of system memory, and an efficient inference runtime such as ONNX Runtime, TensorRT, NNAPI or an equivalent backend.
- **Mobile.** For best performance, a smartphone-class SoC with an integrated GPU/NPU and 8 GB or more of RAM provides substantial headroom, as shown by the Samsung S23 Ultra results.
- **Embedded edge.** An 8 GB Jetson Xavier NX-class device is sufficient for low-latency accelerated inference.
- **CPU only.** A modern 4-core processor is sufficient for real-time operation at the MHEALTH and USC-HAD strides, although accelerator-backed execution is strongly preferred to minimise energy consumption or to support additional application workloads.

Under these conditions, STELLA runs locally without cloud inference, preserving sensor-data privacy while meeting real-time HAR constraints.

## Effect of input configuration

### Number of sensor tokens

| N | GPU p50 (ms) | CPU 4T p50 (ms) | MHEALTH Acc. (%) | MHEALTH F1 (%) | USC-HAD Acc. (%) | USC-HAD F1 (%) |
|---|---|---|---|---|---|---|
| 4 | 9.5 | 149 | 95.93 | 95.29 | 86.98 | 80.04 |
| 8 | 9.9 | 164 | 96.13 | 95.68 | 87.18 | 80.90 |
| **16** | 10.1 | 211 | **96.68** | **96.22** | 86.92 | 81.01 |
| **32** | 10.7 | 301 | 96.12 | 95.40 | **87.45** | **81.58** |
| 64 | 13.4 | 499 | 95.65 | 95.03 | 86.25 | 79.35 |

The optimal token count is dataset-dependent and correlates with window length. On MHEALTH (200-sample windows), N = 16 is optimal; on USC-HAD (500-sample windows), N = 32 performs best, reflecting the higher information content of the longer temporal context. The temporal compression ratios at the respective optima are comparable: 12.5× for MHEALTH (200 samples → 16 tokens) and 15.6× for USC-HAD (500 samples → 32 tokens).

Even N = 4, a 50× compression of MHEALTH's 200-sample window and a 125× compression of USC-HAD's 500-sample window, retains 95.93% and 86.98% accuracy, showing that the encoder extracts a highly compact representation with minimal loss.

On GPU, latency is nearly insensitive to N between 4 and 32 (9.5–10.7 ms) on both datasets, with a step at N = 64 (13.4 ms) marking the onset of quadratic attention scaling. On CPU, latency grows monotonically with N, and N = 64 reaches the real-time threshold (499 ms) on both datasets.

### Input window duration

Windows span 1–6 s for MHEALTH (50 Hz) and 1–10 s for USC-HAD (100 Hz). Bold rows are the default configurations.

| Dataset | Window | Samples | Acc. (%) | F1 (%) | GPU p50 (ms) | CPU 4T p50 (ms) |
|---|---|---|---|---|---|---|
| MHEALTH | 1 s | 50 | 94.75 | 94.16 | 7.72 | 221.2 |
| MHEALTH | 2 s | 100 | 96.38 | 95.88 | 10.24 | 226.7 |
| **MHEALTH** | **4 s** | **200** | **96.68** | **96.22** | **10.31** | **229.7** |
| MHEALTH | 6 s | 300 | 95.85 | 95.35 | 10.54 | 234.4 |
| USC-HAD | 1 s | 100 | 81.68 | 77.29 | 7.86 | 197.9 |
| USC-HAD | 2 s | 200 | 84.56 | 79.99 | 8.49 | 226.0 |
| **USC-HAD** | **5 s** | **500** | **86.92** | **81.01** | **8.95** | **205.4** |
| USC-HAD | 10 s | 1000 | 89.74 | 83.40 | 16.00 | 226.7 |

CPU latency is nearly constant across window durations on both datasets: MHEALTH varies by only 13.5 ms over a 6× range of input sizes (221.2 → 234.4 ms), and USC-HAD by 28.8 ms over a 10× range (197.9 → 226.7 ms). Temporal compression to a fixed N = 16 token sequence makes LLM inference, the dominant cost, independent of window length.

The optimal window duration is dataset-dependent and inversely related to sensor richness. MHEALTH peaks at 4 s and degrades beyond it: 21-channel multi-placement sensors provide enough spatial redundancy that longer windows introduce more label mixing than useful context. USC-HAD, with only 6 channels from a single IMU, keeps improving up to 10 s: the model compensates for reduced modality richness by integrating longer temporal context to resolve ambiguities (for example, distinguishing walking left from walking right requires observing more stride cycles). Sparse-sensor deployments should therefore favour longer acquisition windows, which STELLA accommodates at negligible CPU latency cost.

### Reduced sampling rate

Both datasets are evaluated under two sampling-rate reduction strategies with Butterworth anti-aliasing (order 4):

- **Approach A** (dataset-level decimation) keeps the number of model-input samples fixed and extends the real-time context covered.
- **Approach B** (window-level decimation) keeps the real-time context duration fixed and reduces temporal resolution.

| Dataset | Approach | Rate (Hz) | Samples | Context | Acc. (%) | F1 (%) |
|---|---|---|---|---|---|---|
| MHEALTH | A | 50 (base) | 200 | 4 s | 96.68 | 96.22 |
| MHEALTH | A | 25 | 200 | 8 s | 96.36 | 95.50 |
| MHEALTH | A | 12.5 | 200 | 16 s | 95.73 | 94.85 |
| MHEALTH | A | 6.25 | 200 | 32 s | 94.58 | 85.31 |
| MHEALTH | B | 50 (base) | 200 | 4 s | 96.68 | 96.22 |
| MHEALTH | B | 25 | 100 | 4 s | 96.37 | 95.90 |
| MHEALTH | B | 12.5 | 50 | 4 s | 96.04 | 95.61 |
| MHEALTH | B | 6.25 | 25 | 4 s | 93.99 | 93.00 |
| USC-HAD | A | 100 (base) | 500 | 5 s | 86.92 | 81.01 |
| USC-HAD | A | 50 | 500 | 10 s | 90.29 | 83.87 |
| USC-HAD | A | 25 | 500 | 20 s | 92.96 | 78.47 |
| USC-HAD | A | 12.5 | 500 | 40 s | 90.12 | 50.83 |
| USC-HAD | B | 100 (base) | 500 | 5 s | 86.92 | 81.01 |
| USC-HAD | B | 50 | 250 | 5 s | 86.66 | 80.74 |
| USC-HAD | B | 25 | 125 | 5 s | 85.52 | 78.52 |
| USC-HAD | B | 12.5 | 62 | 5 s | 85.31 | 78.26 |

The two datasets behave qualitatively differently.

**MHEALTH.** Approach B is consistently better, losing less than 0.35 accuracy points at 25 Hz (2× downsampling) and staying above 96% at 12.5 Hz (4×). Approach A's macro F1 collapses at 6.25 Hz (85.31%) because 32-second windows span multiple activity bouts, corrupting majority-vote labels. STELLA operates reliably on MHEALTH-class sensors at 25 Hz or above.

**USC-HAD.** Approach A at 50 Hz (2× downsampling) improves accuracy by 3.37 points over the 100 Hz baseline (90.29% vs. 86.92%), because the fixed 500-sample window now covers 10 seconds instead of 5, and the additional temporal context more than compensates for the halved frequency resolution. Below 25 Hz, F1 collapses (50.83% at 12.5 Hz) as activity bouts are subsumed within windows. Approach B degrades gracefully, losing only 1.61 accuracy points at 25 Hz and stabilising around 85.3% below that. A single-IMU deployment targeting USC-HAD-class activities can therefore reduce its sampling rate from 100 Hz to 50 Hz without accuracy loss, and with a measurable improvement, simply by using the longer temporal context. For MHEALTH-class multi-sensor platforms, 25 Hz is the practical lower bound for reliable operation.

## Future work

INT4 LLM-only quantises the transformer block weights while keeping the embedding table (≈ 154 MB) in FP32. Full INT4 compression of all layers would reduce the checkpoint to approximately 69 MB and the total inference footprint to ~144 MB, enabling deployment on severely RAM-constrained devices such as entry-level wearables. This requires calibrated quantisation (e.g. GPTQ or AWQ) of the embedding table to avoid the NLL-ordering collapse observed with uncalibrated full-model INT8, and is left to future work.
