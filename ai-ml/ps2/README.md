# PS2: What Is Your Model Actually Hearing?

3-way, 1-shot sound recognition on SpurAudio (MFCC features + nearest-support matching),
comparing **matched** and **changed** background conditions.

## Results (test split, 30 episodes, seed 2026; chance = 33.3%)
| Method | Matched (%) | Changed (%) | Gap (pts) |
|---|---:|---:|---:|
| Baseline: MFCC mean + Euclidean | 63.3 | 50.0 | 13.3 |
| Change 1: cosine distance | 60.0 | 52.2 | 7.8 |
| Change 2: add MFCC std | 64.4 | 50.0 | 14.4 |
| Final (combo), chosen on validation | 72.2 | 47.8 | 24.4 |

The method chosen on validation did not improve changed-background accuracy on test. See `REPORT.md` for details and limitations.

## Run from a fresh environment

**Google Colab:** upload `PS2_spuraudio_background_shortcuts.ipynb`, then **Runtime > Run all**.

**Local:**
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook PS2_spuraudio_background_shortcuts.ipynb
```
The notebook downloads only the `validation` and `test` splits (pinned revision) into `spuraudio/`.
The dataset is not stored in this repository.

## Reproducibility
- Dataset revision: see `ps2_outputs/dataset_revision.txt`
- Seeds: validation episodes = 42, test episodes = 2026 (30 episodes each)
- Features: 16 kHz mono, 20 MFCCs, n_fft 512, hop 160, n_mels 40 (mean over time; see report)
- Episodes: `ps2_outputs/validation_episodes.csv`, `ps2_outputs/test_episodes.csv`
- Predictions: `ps2_outputs/predictions_validation.csv`, `ps2_outputs/predictions_test.csv`
- Results: `ps2_outputs/results_validation.csv`, `ps2_outputs/results_test.csv`
- Figures: `ps2_outputs/figures/`

## Files
| File | Purpose |
|---|---|
| `PS2_spuraudio_background_shortcuts.ipynb` | Full pipeline: download, inspect, features, episodes, prediction, evaluation |
| `REPORT.md` | Short report: approach, validation experiments, final test results, inspected examples and answers to the five questions |
| `ps2_outputs/` | Episode CSVs, prediction logs, result tables, figures |
