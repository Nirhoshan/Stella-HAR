# Ablation Study

We ablate eight design axes of STELLA (groups A–H), each evaluated independently on MHEALTH and USC-HAD under identical training conditions: 40 epochs, learning rate 5 × 10⁻⁴, batch size 16, N = 16 sensor tokens and seed 42, with a 5-fold held-out evaluation protocol. The two datasets have contrasting sensor configurations (21-channel multi-placement vs. 6-channel single IMU), so reporting both shows which design choices are universally beneficial and which are dataset-dependent. Dataset details are in the [experimental setup](experimental_setup.md).

## Results

Bold rows are the default configuration of each group.

| Group | ID | Variant | MHEALTH Acc. (%) | MHEALTH F1 (%) | USC-HAD Acc. (%) | USC-HAD F1 (%) | Trainable params |
|---|---|---|---|---|---|---|---|
| A: token aggregation | A1 | Attention output only (H4) | 96.27 | 95.79 | 86.08 | 79.34 | 14.11 M |
| | A2 | Stage-3 only (H3) | 96.22 | 95.57 | 86.40 | 80.17 | 14.11 M |
| | A3 | Stage-3 + attention (H3 + H4) | 96.29 | 95.57 | 86.23 | 79.41 | 14.26 M |
| | **A4** | **Full fusion H2 + H3 + H4** | **96.68** | **96.22** | **86.92** | **81.01** | **14.34 M** |
| B: token mixer | B1 | Full attention in encoder stages | 96.94 | 96.54 | 86.23 | 79.29 | 18.42 M |
| | **B2** | **RepMixer stages** | **96.68** | **96.22** | **86.92** | **81.01** | **14.34 M** |
| C: encoder depth | C1 | Shallow depths (1, 2, 3) | 96.72 | 96.19 | **87.37** | **82.09** | 10.07 M |
| | **C2** | **Default depths (2, 4, 6)** | **96.68** | **96.22** | 86.92 | 81.01 | **14.34 M** |
| | C3 | Deep depths (3, 6, 9) | 96.51 | 95.91 | 86.04 | 80.26 | 18.60 M |
| D: LLM adaptation | **D1** | **Frozen LLM** | **96.68** | **96.22** | **86.92** | **81.01** | **14.34 M** |
| | D2 | Full LLM fine-tuning | 96.36 | 95.80 | 85.40 | 78.02 | 138.78 M |
| | D3 | Partial fine-tuning (last 2 layers) | 95.95 | 95.25 | 87.08 | 80.82 | 28.51 M |
| E: label text | **E1** | **Activity-name labels** | **96.68** | **96.22** | 86.92 | **81.01** | **14.34 M** |
| | E2 | Generic class-ID labels | 96.34 | 95.72 | **87.19** | 80.79 | 14.34 M |
| F: LLM backbone | **F1** | **GPT-2** | **96.68** | **96.22** | **86.92** | **81.01** | **14.34 M (frozen: 117 M)** |
| | F2 | distilgpt2 | 96.12 | 95.83 | 85.71 | 79.43 | 14.34 M (frozen: 82 M) |
| | F3 | gpt2-medium | 97.12 | 96.48 | 87.81 | 82.53 | 14.34 M (frozen: 345 M) |
| | F4 | gpt2-large | 97.97 | 97.28 | 88.10 | 83.81 | 14.34 M (frozen: 774 M) |
| | F5 | facebook/opt-125m | 96.72 | 95.93 | 85.98 | 80.16 | 14.34 M (frozen: 125 M) |
| | F6 | Qwen2.5-0.5B | 96.43 | 95.45 | 82.37 | 79.09 | 14.34 M (frozen: 494 M) |
| | F7 | TinyLlama-1.1B | 96.10 | 95.16 | 81.74 | 78.25 | 14.34 M (frozen: 1.1 B) |
| G: classification head | **G1** | **LLM NLL scoring (GPT-2)** | **96.68** | **96.22** | **86.92** | **81.01** | **14.34 M** |
| | G2 | Linear head | 93.14 | 91.57 | 82.11 | 75.84 | 14.63 M |
| H: prompt | **H1** | **With task prompt** | **96.68** | **96.22** | **86.92** | **81.01** | **14.34 M** |
| | H2 | Without prompt (sensor tokens only) | 94.89 | 93.67 | 82.79 | 76.71 | 14.34 M |

## Multi-scale token aggregation (group A)

Group A evaluates the contribution of each hierarchical representation. Full multi-scale fusion (A4: H2 + H3 + H4) is the strongest overall configuration, and removing any scale consistently reduces F1 on both datasets. Compared with the next-best fused variant, A3 (H3 + H4), full fusion improves F1 by 0.65 points on MHEALTH and 1.60 points on USC-HAD. The larger gain on USC-HAD suggests that the coarse-grained H2 representation is especially useful for sparse single-IMU data, where global temporal structure carries more discriminative information. Multi-scale fusion is therefore a universally beneficial design choice for STELLA.

## RepMixer vs. self-attention (group B)

On MHEALTH, B1 (full attention) marginally outperforms RepMixer (B2) by 0.32 F1 points. On USC-HAD, the relationship inverts: B2 outperforms B1 by 1.72 F1 points. Across both datasets, RepMixer is the consistently stronger or equally competitive choice, while using 22.2% fewer parameters (14.34 M vs. 18.42 M). We attribute the inversion on USC-HAD to its longer 500-sample input sequences, where early-stage self-attention incurs a higher quadratic cost and offers less benefit than the locally periodic convolutional inductive bias suited to single-IMU signals. We retain RepMixer (B2) as the universal default.

## Encoder depth (group C)

Adding parameters beyond the default depth does not help, and the shallow encoder is competitive or superior. On MHEALTH, C1 (shallow) and C2 (default) are statistically indistinguishable (96.72% vs. 96.68%, within the ±4.01% cross-fold standard deviation). On USC-HAD, C1 outperforms C2 by a larger margin (87.37% vs. 86.92% accuracy; 82.09% vs. 81.01% F1), suggesting that for single-IMU signals with higher activity ambiguity, the stronger regularisation of a shallower encoder is beneficial. The deep encoder C3 underperforms both on both datasets. The shallow configuration (C1, 10.07 M trainable parameters) delivers equal or better accuracy than the default (C2, 14.34 M) with 30% fewer parameters and should be preferred for memory-constrained deployments.

## LLM adaptation (group D)

Keeping the LLM frozen (D1) is more reliable than fine-tuning it. Full fine-tuning (D2) trains all 138.78 M parameters yet lowers F1 on both datasets, most clearly on USC-HAD (78.02% vs. 81.01%). Fine-tuning only the last two layers (D3) raises USC-HAD accuracy slightly (87.08% vs. 86.92%) but lowers F1 on both datasets. The advantage of the frozen LLM is largest on the sparse-sensor USC-HAD dataset.

## Label text (group E)

Activity-name labels (E1) give higher F1 than generic class-ID labels (E2) on both datasets, with a clearer gain on MHEALTH (96.22% vs. 95.72%) than on USC-HAD (81.01% vs. 80.79%, where class-ID labels reach slightly higher accuracy). The benefit of semantic labels therefore depends on sensor richness.

## LLM backbone (group F)

Scaling the backbone within the GPT family improves performance on both datasets: gpt2-medium (F3) and gpt2-large (F4) raise F1 to 96.48% and 97.28% on MHEALTH and to 82.53% and 83.81% on USC-HAD, while the smaller distilgpt2 (F2) is below GPT-2. Non-GPT backbones do not give consistent gains despite similar or larger parameter counts: OPT-125m (F5), Qwen2.5-0.5B (F6) and TinyLlama-1.1B (F7) all fall below GPT-2 on USC-HAD and in MHEALTH F1. GPT-2 remains the best efficiency–performance default, and larger GPT variants can be used when additional compute and memory are available.

## Classification head (group G)

The LLM-based NLL scoring head is essential. Replacing it with a conventional linear classifier (G2) lowers F1 by 4.65 points on MHEALTH (91.57%) and 5.17 points on USC-HAD (75.84%).

## Task prompt (group H)

Removing the task prompt and feeding only the sensor tokens (H2) lowers F1 by 2.55 points on MHEALTH (93.67%) and 4.30 points on USC-HAD (76.71%).

## Summary

The cross-dataset ablation yields five universally stable design principles and two dataset-sensitive findings.

Universally stable:

1. Full multi-scale fusion (A4) is consistently the strongest aggregation strategy, confirming the value of combining the H2, H3 and H4 representations.
2. RepMixer (B2) provides the most robust encoder trade-off, matching or approaching self-attention on MHEALTH while outperforming it on the harder USC-HAD benchmark with fewer parameters.
3. Increasing encoder depth beyond the default brings no accuracy benefit and often hurts, while the shallow encoder remains competitive and may be preferable for memory-constrained deployment.
4. Freezing the LLM (D1) is more reliable than full or partial fine-tuning, especially on the sparse-sensor USC-HAD dataset.
5. The LLM-based NLL scoring head is essential: replacing it with a conventional linear classifier causes substantial drops on both datasets.

Dataset-sensitive:

1. The benefit of semantic labels depends on sensor richness, improving MHEALTH more clearly than USC-HAD.
2. Scaling the LLM backbone improves performance most reliably within the GPT family, while non-GPT backbones do not provide consistent gains despite similar or larger parameter counts.

Together, these findings show that STELLA is strongest when the sensor tokenizer, multi-scale fusion, frozen GPT-style language backbone, task prompting and NLL-based activity scoring are retained as a unified design. GPT-2 remains the best efficiency–performance default, while larger GPT variants can be used when additional compute and memory are available.
