# Local validation — 2026-11-29

Independent course copy of upstream commit `4ef3599412f12f2c5db08a241e90e1ef709eae44`. Source repository unchanged.

| Check | Actual outcome |
|---|---|
| Canonical archive verification | 24,000 image scores, 12 table rows verified; exit 0 |
| DINOv2/SigLIP2 table reconstruction | exit 0; all regenerated means agree with archived table within 1e-7 relative / 1e-9 absolute tolerance |
| Unit tests | 94 passed in 18.05 seconds; exit 0 |
| Fresh GPU training / image generation | Not performed in this course packaging run |
| RTX A5000 resource measurement | Not performed |

Existing Python 3.11.9 environment reused; this is not a clean-install test. See [manifest](evidence/20261129/manifest.json), [environment](evidence/20261129/environment.txt), [result table](evidence/20261129/RESULTS.md), [CSV metrics](evidence/20261129/results.csv), [execution log](evidence/20261129/experiment_log.csv), and the three text logs in the same directory. Local machine paths were redacted in the shared copies; numeric results were not changed.

These checks establish consistency and provenance binding of released scoring artifacts. They do not independently establish upstream EEG preprocessing correctness or regenerate model predictions. The source's statistical and generalization limitations still apply. The research training and generation were completed on a separate computer. See the completed-run log and bindings in evidence/20261129 for the original GPU records. Public checkpoint availability and an independent A5000 resource profile are separate reproducibility questions, not unfinished original experiments.
