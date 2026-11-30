# EEG-Diffusion — course reproducibility submission

## 1. Project
EEG-conditioned visual reconstruction using repeat-aware semantic conditioning, predicted layout and a frozen diffusion generator. This course repository preserves the research source from commit `4ef3599412f12f2c5db08a241e90e1ef709eae44`. The original research repository is unchanged.

## 2. Research objective
Evaluate whether M1a+D2 improves photograph reconstruction under a common renderer, while measuring object naming separately. The main comparison contains six methods, ten participants and R4/R80 repeat budgets. Native-pipeline and historical experiments have different protocols and are reported separately.

## 3. Repository structure and entry points
| Component | Entry |
|---|---|
| Course instructions and acceptance checklist | [course/README.md](course/README.md) |
| Environment, configurations, checkpoints and provenance | [Reproducibility map](course/REPRODUCIBILITY_MAP.md) |
| Portable numerical package and tests | [src](src), [tests](tests) |
| Current training, inference and scoring implementation | [Research code](research/eeg_stack_20261112/code) |
| Public data preparation | [Input recipes](research/eeg_stack_20261112/public_inputs/README.md) |
| Main experiment, paper and figures | [ICME package](research/icme2027/README.md) |
| Completed experiment receipts and CPU audit | [Course evidence](course/evidence/20261129) |

## 4. Hardware
The archived-score audit runs on CPU. Recorded research generation used NVIDIA A800-SXM4-80GB; layout-fit receipts separately record A40 hardware. NVIDIA RTX A5000 is the course replay target, **not an already measured run in this submission**. Begin with a matched participant subset and record peak allocated/reserved VRAM and wall time. Source EEG plus selected arrays occupy approximately 33.14 GB, excluding photographs, models, temporary files and outputs; this is not a RAM requirement or total storage estimate.

## 5. Software
Use Python 3.11 for the closest match to the local CPU audit. [pyproject.toml](pyproject.toml) declares the portable dependencies; [recorded environment](course/evidence/20261129/environment.txt) describes the existing audit environment, not a validated clean GPU installation. Generation receipts record PyTorch 2.3.0+cu121 and CUDA 12.1. See the [environment distinctions](course/REPRODUCIBILITY_MAP.md).

## 6. Installation and quick CPU audit
From PowerShell, in the parent folder where you want the clone:
```powershell
git clone https://github.com/wenzhaohan-cs/EEG-Course-2026.git
cd EEG-Course-2026
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe course\check_submission.py
.\.venv\Scripts\python.exe course\audit.py --out outputs\course-audit\run01
```
Use a new output directory for each audit. On Linux, create the venv with `python3 -m venv .venv` and use `.venv/bin/python` with forward-slash script paths. This command sequence checks archived results; it does not train or regenerate images.

## 7. Dataset
THINGS-EEG2: [pinned EEG release](https://huggingface.co/datasets/Haitao999/things-eeg/tree/944f0d50e37e125eb6b7b98d14a41571c9ed0ef7), [official photographs](https://osf.io/y63gw/), and [pinned visual targets](https://huggingface.co/datasets/fakekungfu/Brain-HIVE_Visual_Embeddings/tree/4efe61ddfde96eea962c391ec01736d42d9b60ef). Follow provider terms; raw participant EEG is not distributed here.

## 8. Preprocessing
Follow the [public-input preparation and verification commands](research/eeg_stack_20261112/public_inputs/README.md) in their own CPU environment. They download pinned assets, index photographs, prepare and verify 17-channel EEG, build visual references and hand off inputs to the benchmark workspace. Preserve train/test photo identities and physical repeat order. Expected training/test arrays are 16,540 x 4 x 17 x 250 and 200 x 80 x 17 x 250.

## 9. Training and inference
Use the [prepared-workspace GPU protocol](research/eeg_stack_20261112/PAPER_BENCHMARK_PROTOCOL.md), including generator assets, training targets, alignment and layout registration. The shared stages are backbone, rep, swap and d2 in `paper_training.py`; single-query inference is `paper_shared_infer.py`. These are real entry points, but depend on the full staged GPU environment. See [commands and prerequisites](course/REPRODUCIBILITY_MAP.md). Installing the CPU package alone is insufficient.

## 10. Evaluation and outputs
The audit verifies canonical score packets, rebuilds DINOv2/SigLIP2 tables in a private copy, and runs tests. Outputs are `manifest.json`, `environment.txt`, step logs, `tests.xml` and reconstructed tables inside `table_work/` under the chosen output directory. Generation produces PNG images; score packets and aggregates are separate evidence. [Table-to-evidence map](course/REPRODUCIBILITY_MAP.md).

## 11. Reported results
The archived common-renderer comparison contains 24,000 outputs. DINOv2 photograph Top-1: M1a+D2 8.20% versus Brain-HiVE 4.45% at R4, and 16.25% versus 7.55% at R80. SigLIP2 naming intervals include zero; photograph improvement does not establish a reliable naming improvement. See [result tables](course/evidence/20261129/RESULTS.md), [machine-readable scores](course/evidence/20261129/results.csv) and [actual local validation](course/LOCAL_VALIDATION.md). The existing local audit passed 94 tests; that is not a fresh GPU replay.

## 12. Pretrained models and checkpoints
SDXL-Turbo and Fusion Prior are pretrained components. Study-specific EEG and layout checkpoints are additional requirements. [Checkpoint index](course/REPRODUCIBILITY_MAP.md) links public assets, training entries and recorded hashes. A hash does not supply a missing weight file. Public availability or complete reconstruction of every learned weight still needs independent verification.

## 13. Citations, contribution and licensing
See [CITATION.cff](CITATION.cff), [LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [component provenance](course/REPRODUCIBILITY_MAP.md). The team identifies the upstream EEG-Diffusion project as jointly maintained; this course packaging does not infer individual authorship. External models, datasets, figures and author-released native results retain their own attribution and terms.

## 14. AI disclosure and submission status
See [AI_DISCLOSURE.md](AI_DISCLOSURE.md). AI assisted course documentation, the supplementary audit/check scripts and organization; researchers must confirm research-stage AI use and individual contributions. Completed remote experiments, local archived-score checks and independent GPU replay are distinct. Submit [this public repository](https://github.com/wenzhaohan-cs/EEG-Course-2026) and retain public access through course end. Outstanding acceptance checks are listed in [the course guide](course/README.md).

---

## Preserved research overview
The following tables and interpretation are retained from the research source; historical evidence is not merged into the current main comparison.

# EEG-Diffusion

EEG-to-image reconstruction from one participant's physical EEG presentations. We measure whether each generated image depicts the viewed object and how closely it preserves the source photograph.

[ICME 2027 manuscript and experiment package](research/icme2027/README.md) · [中文实验总结](docs/OBJECT_LOG_REVIEW.md) · [Training and inference](research/eeg_stack_20261112/PAPER_BENCHMARK_PROTOCOL.md) · [Public inputs](research/eeg_stack_20261112/public_inputs/README.md)

[![checks](https://github.com/Botwwt/EEG-Diffusion/actions/workflows/checks.yml/badge.svg)](https://github.com/Botwwt/EEG-Diffusion/actions/workflows/checks.yml)

## Official THINGS-EEG2 reconstruction

The full common-renderer experiment covers ten participants, 200 unseen concepts and two physical repeat budgets. Each method produces one image per query from EEG. All six methods have access to the same ten-participant training split and use the same generator, predicted layout, empty prompt and seed schedule. The evaluator uses the same official gallery and complete 1,854-entry vocabulary for every method.

Each row summarizes 2,000 reconstructions. Naming is Top-1 over 1,854 names, and photo retrieval is Top-1 over 200 originals. Bold marks the best point estimate for each metric at a given repeat budget.

### R4 · Four EEG presentations

| Method | CLIP name ↑ | SigLIP2 name ↑ | CLIP photo ↑ | DINOv2 photo ↑ | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP two-way ↑ | EffNet ↓ | SwAV ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Brain-HiVE | 0.35% | 0.50% | 3.05% | 4.45% | 0.1647 | 0.3719 | 0.7518 | 0.7684 | 0.6105 | 0.6495 | 0.9459 | 0.6356 |
| ATM | 0.40% | 0.36% | 3.20% | 3.85% | 0.1608 | 0.3592 | 0.7397 | 0.7564 | 0.6009 | 0.6336 | 0.9515 | 0.6438 |
| NICE | 0.45% | 0.36% | 3.10% | 3.20% | 0.1580 | 0.3613 | 0.7220 | 0.7459 | 0.5985 | 0.6274 | 0.9537 | 0.6439 |
| EEGNet | 0.20% | 0.45% | 2.90% | 3.90% | 0.1580 | 0.3529 | 0.7250 | 0.7486 | 0.5910 | 0.6311 | 0.9532 | 0.6443 |
| Ridge | 0.30% | 0.15% | 1.25% | 1.55% | 0.1719 | 0.3998 | 0.6644 | 0.6676 | 0.5524 | 0.5722 | 0.9494 | 0.6186 |
| EEG-Diffusion (ours) | **1.00%** | **0.92%** | **6.40%** | **8.20%** | **0.1883** | **0.4182** | **0.7911** | **0.8201** | **0.6715** | **0.7073** | **0.9089** | **0.5830** |

### R80 · Eighty EEG presentations

| Method | CLIP name ↑ | SigLIP2 name ↑ | CLIP photo ↑ | DINOv2 photo ↑ | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP two-way ↑ | EffNet ↓ | SwAV ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Brain-HiVE | 0.95% | 1.32% | 6.45% | 7.55% | 0.1862 | 0.3617 | 0.8009 | 0.8441 | 0.6719 | 0.7284 | 0.9176 | 0.5952 |
| ATM | 0.50% | 0.56% | 4.85% | 5.55% | 0.1761 | 0.3520 | 0.7812 | 0.8233 | 0.6418 | 0.6916 | 0.9331 | 0.6147 |
| NICE | 0.80% | 0.46% | 4.25% | 5.20% | 0.1671 | 0.3488 | 0.7686 | 0.8165 | 0.6420 | 0.6843 | 0.9352 | 0.6108 |
| EEGNet | 0.40% | 0.46% | 3.90% | 3.95% | 0.1745 | 0.3549 | 0.7575 | 0.7996 | 0.6140 | 0.6709 | 0.9435 | 0.6152 |
| Ridge | 0.35% | 0.35% | 1.30% | 1.85% | 0.1817 | 0.3968 | 0.6616 | 0.6717 | 0.5623 | 0.5771 | 0.9482 | 0.6146 |
| EEG-Diffusion (ours) | **2.40%** | **2.08%** | **11.45%** | **16.25%** | **0.2384** | **0.4267** | **0.8769** | **0.9158** | **0.7782** | **0.7990** | **0.8540** | **0.5272** |

The paired gains in DINOv2 exact-photograph retrieval are 3.75 percentage points [1.05, 6.70] at R4 and 8.70 [5.25, 12.30] at R80. The SigLIP2 naming intervals include zero. [Scoring details and paired intervals](research/icme2027/experiments/full-metric-benchmark/RESULTS.md) · [R80 fixed samples](research/icme2027/experiments/full-metric-benchmark/figures/common-r80-fixed-panel.png)

### R80 · Native pipelines

Each row covers the same ten participants and 200 official photos, with one image per query and a common evaluator. ATM and CognitionCapturer use author-released images. Brain-HiVE and ENIGMA use reproduced native pipelines.

| Method | CLIP name ↑ | SigLIP2 name ↑ | CLIP photo ↑ | DINOv2 photo ↑ | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP two-way ↑ | EffNet ↓ | SwAV ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ATM | 1.050% | 1.375% | 7.200% | 9.200% | 0.1314 | 0.3142 | 0.7613 | 0.8353 | 0.6922 | 0.7399 | 0.9026 | 0.5906 |
| CognitionCapturer | 0.550% | 0.713% | 5.150% | 7.050% | 0.1509 | 0.3565 | 0.7546 | 0.8127 | 0.6699 | 0.7159 | 0.9096 | 0.5887 |
| Brain-HiVE | 2.025% | **2.275%** | 12.050% | 13.450% | 0.1951 | 0.3288 | 0.8330 | 0.8948 | 0.7476 | 0.7998 | 0.8783 | 0.5654 |
| ENIGMA | 1.913% | 1.975% | **13.150%** | **16.200%** | 0.1818 | 0.3319 | 0.8473 | 0.9069 | 0.7716 | **0.8256** | 0.8675 | 0.5430 |
| EEG-Diffusion (ours) | **2.550%** | 2.075% | 11.400% | 16.150% | **0.2384** | **0.4267** | **0.8769** | **0.9158** | **0.7786** | 0.7992 | **0.8540** | **0.5272** |

[Native training and sampling settings](docs/PAPER_UNIFORM_RECONSTRUCTION.md) · [Native score audit](research/icme2027/NATIVE.md)

## Method

The image condition combines a repeat-weighted EEG waveform with features from individual presentations. A separate EEG readout predicts the coarse starting layout. During training, the model draws four images from EEG for four photographs of the same concept using shared diffusion noise. It learns a bidirectional assignment between the generated images and their individual sources. The loss differentiates through all four denoising steps.

The two layout controls and their scores are available in the manuscript package. The compact personal decoder and the full set of historical protocols are available in the archive.

[Method and hyperparameters](research/icme2027/paper/source/manuscript.tex) · [Training controls](research/icme2027/README.md#结果) · [Compact single-query baseline](research/eeg_stack_20261112/code/paper_object_infer.py)

## Reproduce

[The ICME 2027 package](research/icme2027/README.md#复核与复现) includes the 24,000-image common-renderer score packets, model and stimulus bindings, and scripts for verification and table reconstruction. [GPU replay](research/eeg_stack_20261112/PAPER_BENCHMARK_PROTOCOL.md) and the [input guide](research/eeg_stack_20261112/public_inputs/README.md) describe the EEG, images, and pretrained weights needed for generation.

The historical paired benchmark covers 368 participant–method–budget combinations and 103,600 scored image outputs, including released ATM images. The archive stores individual observations and input hashes.

```bash
python -m pip install -e '.[dev]'
python research/eeg_stack_20261112/code/package_paper_scores.py --unpack research/eeg_stack_20261112/results/paper_benchmark_scores.zip outputs/paper-benchmark/verified
python research/eeg_stack_20261112/code/build_paper_benchmark_report.py --root outputs/paper-benchmark/verified
python -m pytest -q
```

## Experiment archive

- [Historical experiments by research question](research/eeg_stack_20261112/README.md)
- [Paired participant-level benchmark](docs/PAPER_BENCHMARK_RESULTS.md) and [earlier experimental decisions](docs/OBJECT_LOG_REVIEW.md)
- [ObjEEG-Diff report](research/eeg_stack_20261112/OBJ_RECOG_BENCHMARK_REPORT.md) for test-time adaptation and candidate selection
- [Calibrated object task](docs/OBJECT_FIDELITY.md), [12-object replication](docs/TRIAL_OBJECT_PERSONAL12.md), and [galleries](research/eeg_stack_20261112/gallery/GALLERY.md)

[Citation](CITATION.cff) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
