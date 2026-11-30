# Reviewer navigation and evidence map

Updated 2026-11-30. This index organizes existing research artifacts. It is not an executable training configuration or a record of a new GPU run.

## Active workflow and expected outputs

Run CPU commands from the repository root. Run GPU commands only after following the linked staging instructions.

| Stage | Implementation / command | Prerequisite | Output |
|---|---|---|---|
| Submission checks | `python course/check_submission.py` | Python 3.11, complete checkout | Console check summary; nonzero exit on inconsistency |
| Archived-score reproduction | `python course/audit.py --out outputs/course-audit/new-run` | Installed `.[dev]`; new output directory | Manifest, logs, environment, tests and reconstructed tables |
| Public data preparation | [Public-input guide](../research/eeg_stack_20261112/public_inputs/README.md) | Provider access, CPU preprocessing environment, disk space | Verified EEG arrays, identities, galleries and provenance under configured roots |
| GPU workspace preparation | [prepare_paper_benchmark.py](../research/eeg_stack_20261112/code/prepare_paper_benchmark.py) | Staged data, generator, visual targets and external implementation | Prepared benchmark model/data layout |
| Shared training | [paper_training.py](../research/eeg_stack_20261112/code/paper_training.py), stages `backbone rep swap d2` | Registered split, aligned targets, CUDA environment | Shared encoder and D2 checkpoint stages |
| Layout registration / rendering | [paper_render.py](../research/eeg_stack_20261112/code/paper_render.py) | Trained shared fit and prepared workspace | Registered layout and generated-image receipts |
| Single-query inference | [paper_shared_infer.py](../research/eeg_stack_20261112/code/paper_shared_infer.py) | Registered shared and participant layout fits; float EEG array | One PNG image |
| RGB evaluation | [paper_score.py](../research/eeg_stack_20261112/code/paper_score.py) | Generated images, official photos and scorer assets | Per-query image scores |
| Full common-renderer table | [collect_results.py](../research/icme2027/experiments/full-metric-benchmark/collect_results.py) via audit wrapper | Canonical, DINOv2 and SigLIP2 packets | Recomputed result JSON and Markdown tables |

### Shared GPU entry points

Follow [the complete protocol](../research/eeg_stack_20261112/PAPER_BENCHMARK_PROTOCOL.md) first. The following is the shared model branch, not the personal-model branch:

```bash
code="$RAD_ROOT/code"
export EEG_RUNS_ROOT="$RAD_ROOT/fits/shared"
for stage in backbone rep swap d2; do
    python "$code/paper_training.py" "$stage"
done
python "$code/paper_render.py" --subject 1 --arms d2-reference --budgets official-r4
python "$code/paper_shared_infer.py" --eeg one_query.npy --subject 1 --seed 20261125 --output reconstruction.png
```

`one_query.npy` must be prepared by the reviewer: four or eighty physically measured presentations, 17 posterior channels, 250 samples, floating point, finite values, and the registered channel order. The output PNG must not already exist. The single-query seed shown here is an example; it is **not** the per-query seed schedule of the reported full benchmark.

`RAD_ROOT`, `ARCHIVE` and `EEG_RUNS_ROOT` are workspace variables defined by the staging protocol. [common.py](../research/eeg_stack_20261112/code/common.py) resolves these paths. Do not replace them with paths from another machine. Historical Slurm submission examples depend on a site-local environment and are not standalone Windows commands. Archived source bytes have not been rewritten to make them look portable.

## Environment separation

| Environment | Recorded requirements | What has been verified |
|---|---|---|
| Portable CPU audit | Python >=3.11; NumPy >=1.24,<3; dev extras in [pyproject.toml](../pyproject.toml) | Existing Windows Python 3.11.9 environment: canonical check, table rebuild, 94 tests; see [record](LOCAL_VALIDATION.md) |
| Public input preparation | Python 3.11, NumPy 1.26.4, CPU PyTorch 2.3.0, PyArrow 18.1.0, Pillow, safetensors, einops | Versions and installation commands are documented in the public-input guide; this is separate from CUDA training |
| Archived generation | PyTorch 2.3.0+cu121, CUDA 12.1, NVIDIA A800-SXM4-80GB | Recorded by the 120 generation receipts; not a fresh clean-install validation |
| Course RTX A5000 replay | Full training/scoring dependency lock and measured resource envelope still require validation | No A5000 timing or peak-memory measurements claimed |

The [CPU environment snapshot](evidence/20261129/environment.txt) records what was installed during the audit; it may contain packages unrelated to the model. Do not present it as a CUDA lock file. The CPU preprocessing torch installation should not overwrite a prepared CUDA environment. The [existing CI workflow](../.github/workflows/checks.yml) runs portable tests and archive checks; its presence does not prove that the latest remote run passed.

## Configuration index and scope

These values are indexed from [parameter notes](../research/icme2027/paper/parameter-notes.md), the shared training implementation and the generation receipts. Keep the original files as the source of truth. This descriptive table is not accepted by a `--config` flag.

| Setting | Recorded value / source |
|---|---|
| Main comparison | Six encoders, ten participants, 200 test photographs each, R4 and R80; 24,000 outputs |
| R4 repeat selection | Physical presentations 0,1,2,3; session-balanced 0,20,40,60 is a separate sensitivity analysis |
| R80 conditioning | Twenty nonoverlapping four-repeat predictions averaged before one draw |
| Renderer | Four denoising steps, one draw per query, empty prompt, 512-pixel output |
| D2 groups per update | Four groups of four same-object photographs: 16 generated images per update |
| EEG readout | Weighted waveform / individual-trial features: 0.72 / 0.28 |
| Layout | 256-dimensional basis; 80% coarse-scale RMS calibration fitted on training data |
| Sampling coefficients | 0.75 first-step blend; later corrections 0.11 and 0.02 |
| Matching score weights | Visual 0.60 and 0.25; layout 0.15 |
| D2 objective | Logit multiplier 15; positive term 0.5; residual penalty 0.05 |
| Residual architecture | Hidden dimension 128; norm cap 35% |
| Shared cross-person weight | Default 0.25 in backbone, representation and swap stages; see training source |
| Seeds and exact configurations | Per-run bindings and original `render.json` receipts; do not replace with one global inference seed |

Learning rates and update counts are stage-specific. Consult [training code](../research/eeg_stack_20261112/code/paper_training.py) and its imported stage implementations rather than assuming one value for all models. A complete validated machine-readable GPU launch configuration remains an acceptance task.

## Reported results to evidence

| Reported item | Evidence / reproduction entry | Interpretation boundary |
|---|---|---|
| Common-renderer R4/R80 main tables | [Original table and intervals](../research/icme2027/experiments/full-metric-benchmark/RESULTS.md), [recomputed CSV](evidence/20261129/results.csv), [collector](../research/icme2027/experiments/full-metric-benchmark/collect_results.py) | Same renderer comparison; 2,000 outputs per method/budget |
| DINOv2 Top-1 improvement | Same table: R4 8.20 vs 4.45%; R80 16.25 vs 7.55% | Photograph retrieval; not proof of reliable object naming |
| Independent naming | SigLIP2 results and paired intervals in the same table | Intervals include zero for the reported comparison |
| Canonical score/image bindings | [Canonical audit](../research/icme2027/paper/evidence/common-renderer-audit.json), [verifier output](evidence/20261129/verify_canonical.txt) | Verifies supplied packets, not newly generated images |
| Completed generation runs | [120-row log](evidence/20261129/completed_gpu_experiments.csv), [bindings](evidence/20261129/completed_gpu_bindings.json) | Execution dates absent from a receipt remain unrecorded |
| Native-pipeline comparison | [Native report](../research/icme2027/NATIVE.md), [native audit](../research/icme2027/paper/evidence/native-table-audit.json) | ATM/CognitionCapturer author-released outputs and reproduced native pipelines are distinct from the common renderer |
| Visual examples | [Fixed-order panels](../research/icme2027/experiments/full-metric-benchmark/figures) | Illustrations do not replace full-query metrics |
| Local execution | [Manifest](evidence/20261129/manifest.json), [log](evidence/20261129/experiment_log.csv), [tests](evidence/20261129/tests.txt) | CPU audit only; no GPU training claim |

## Model and checkpoint index

| Required asset | Source or reconstruction entry | Availability boundary |
|---|---|---|
| SDXL-Turbo pretrained generator | [Provider model](https://huggingface.co/stabilityai/sdxl-turbo); staging protocol | Subject to provider terms; model page alone is not a complete runtime lock |
| Fusion encoder, projection, attention adapter | [Pinned Fusion Prior](https://huggingface.co/fakekungfu/Fusion-Prior-H14_B32_VAE/tree/135a284109e71f5cde3d3e6d5dee6268a3c7987a); [manifest](../research/eeg_stack_20261112/public_inputs/public_manifest.json) | Public provider assets; hashes documented in input guide |
| Shared backbone / representation / swap | `paper_training.py backbone`, `rep`, `swap` | Rebuild entry exists; independent end-to-end rebuild not performed in course packaging |
| Shared D2 residual | `paper_training.py d2`; referenced by `paper_shared_infer.py` | Requires the fitted swap encoder and registered split; a recorded hash is not a download |
| Participant-specific layout | `paper_render.py --subject 1 --arms d2-reference --budgets official-r4` after preparation | Must register each required participant; not interchangeable with another participant's fit |
| Other common-renderer EEG encoders | [Uniform baseline implementation](../research/eeg_stack_20261112/code/paper_uniform_baselines.py); per-run checkpoint hashes | Access to every learned weight or complete rebuild remains to be verified |
| Vision scorers | [Independent naming implementation](../research/icme2027/experiments/full-metric-benchmark/code/paper_independent_naming.py), collector and RGB scorer | Obtain required frozen weights under their provider terms |

Exact per-run checkpoint, split and receipt hashes are in [completed_gpu_bindings.json](evidence/20261129/completed_gpu_bindings.json). Its `receipt_member` identifies the `render.json` member in [common-canonical-scores.tar](../research/icme2027/experiments/full-metric-benchmark/common-canonical-scores.tar); that member contains the full per-query seed list. The archive itself is bound by `source_archive_sha256`.

## Contributions, reuse and historical scope

| Component | Provenance and responsibility |
|---|---|
| Preserved research source and results | Imported from jointly maintained Botwwt/EEG-Diffusion at 4ef3599412f12f2c5db08a241e90e1ef709eae44. The team must confirm individual contributions; repository import is not evidence of who wrote each line. |
| External models, datasets and native releases | Retain [third-party notices](../THIRD_PARTY_NOTICES.md), [citations](../CITATION.cff) and provider terms. Native author-released images are not described as locally retrained results. |
| Course documentation, audit and submission checker | Added with AI assistance; see [AI disclosure](../AI_DISCLOSURE.md). They organize and check supplied evidence without creating research scores. |
| Historical experiments | Older retrieval, SwapDiff/O-series and personal-model results retain their own configurations and denominators. Use current ICME/common-renderer entries for the current main table. |

No training code was renamed, no source archive was altered, and no unrecorded learning rate, checkpoint URL, execution date or A5000 measurement was filled in by inference. Before final submission, authors should confirm their contribution disclosure and perform the remaining independent replay checks in the [course guide](README.md).
