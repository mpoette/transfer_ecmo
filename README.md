# Transfer Learning for VV-ECMO Mortality Prediction

Reference code for:

> **When More Data is Not Better: Physiological Drift Explains Transfer Learning Failure in Rare ICU Populations**
> M. Poette, S. Mouysset, D. Ruiz, J.-M. Alliot, F. Vardon, V. Minville
> *AIME 2026 — 24th International Conference on AI in Medicine*, Ottawa, Canada.

This repository contains the experimental pipeline used to compare four learning paradigms (Baseline, Direct, Zero-Shot, Fine-Tuning) on a small VV-ECMO target cohort (`D_E`, n = 148) using a larger source cohort of mechanically ventilated patients (`D_V`, n = 5,731), as well as the SHAP analysis behind the physiological-drift discussion.

---

## Repository layout

```
.
├── transfer_learning_ecmo.py    # main pipeline (CLI, all paradigms, SHAP)
├── README.md                    # this file
└── models_toolbox/              # PyTorch wrappers (LSTM + InceptionTime)
    ├── lstmTimeModified.py      # train / fine_tune / evaluate / Platt T
    └── inceptionTimeModified.py # alternative architecture, same API
```

The CHU Toulouse data used in the paper cannot be redistributed (institutional EHR, single-center). The code is written so that any 24-hour-window ICU dataset with the schema documented in `load_cohorts` can be plugged in (e.g. MIMIC-IV, eICU, or local data).

---

## Usage

```bash
python transfer_learning_ecmo.py \
    --source path/to/ventilated_cohort.parquet \
    --target path/to/ecmo_cohort.parquet \
    --output-dir ./results \
    --n-seeds 100
```

Outputs:

- `auc_per_seed.csv`  — one row per seed, AUC for every paradigm × architecture
- `auc_summary.csv`   — mean ± std across seeds (Table 2 of the paper)
- `shap_importance.npz` — feature importance arrays (Figure 1)
- `lstm_*_seed*.pt`   — LSTM checkpoints (one per paradigm × seed)

Useful flags: `--skip-lstm` for a fast classical-models-only run, `--shap-only` to regenerate Figure 1 without retraining everything.

---

## Methodological notes (companion to the AIME submission)

These notes complement Section 2 of the paper. They give the implementation-level details that would not fit in 5 pages and that some reviewers asked about.

### 1. Class imbalance

Mortality rates per cohort:

| Cohort | n     | Deaths | Imbalance ratio (neg/pos) |
| ------ | ----- | ------ | ------------------------- |
| `D_V`  | 5,731 | 1,325 (23.1 %) | ≈ 3.33                    |
| `D_E`  | 148   | 25 (16.9 %)    | ≈ 4.92                    |

Imbalance is handled at training time, not by resampling:

- **XGBoost** — `scale_pos_weight = n_neg / n_pos`, recomputed on every training fold (so it differs between source-only training and target-only / fine-tuning training).
- **Random Forest** — `class_weight="balanced"`.
- **LSTM** — `BCEWithLogitsLoss(pos_weight = n_neg / n_pos)`, recomputed inside the wrapper on whichever training fold is active.

We deliberately avoided SMOTE / minority oversampling: with only ~100 training patients in `D_E`, synthetic samples in a 76-dimensional aggregated feature space tend to inflate test-set AUC without adding generalizable signal, and the literature on small-cohort tabular models is consistent on this point.

### 2. Fine-tuning strategies (one per architecture)

There is no single "fine-tuning" recipe — each model family has its own. We used the following:

**XGBoost.** `process_type="update"` with `updater="refresh"`, starting from the source booster. This re-walks every existing tree on the target data and updates the leaf values to minimize loss on `D_E`. The tree *structure* learned from `D_V` is preserved; only the predictions are recalibrated. Learning rate is reduced from 0.05 (source training) to 0.02 (fine-tuning) so that the leaf-value updates stay small relative to the number of target patients available. `num_boost_round = 100`.

**Random Forest.** `warm_start=True`, growing 50 additional trees on the target data on top of the 100 source-trained trees (`n_estimators` 100 → 150). The original 100 trees are not modified — only the 50 new ones see `D_E`. Final predictions are the average of all 150 trees, which softly down-weights the source signal while injecting target-specific decisions. Hyperparameters of the new trees match the source forest (`max_depth=10`, `min_samples_split=10`, `min_samples_leaf=5`).

**LSTM.** *Shallow (partial-unfreezing) fine-tuning*, not full-network fine-tuning. We load the source checkpoint and call `set_trainable_last_k_layers(model, last_k_layers=1, train_linear=True)`, which **freezes the first LSTM layer entirely** and re-trains only (i) the second (top) bidirectional LSTM layer and (ii) the LayerNorm + linear classifier head. With `n_train ≈ 100` target patients, this is the conservative choice: full-network fine-tuning catastrophically forgets the source representations after one or two epochs, while partial unfreezing preserves the low-level physiological encoders learned on `D_V` and lets only the population-specific decision boundary adapt. Optimizer: Adam with `lr = 2e-4` (vs. `1e-3` for source training, i.e. divided by 5), weight decay 0, gradient clipping 0.5, cosine annealing scheduler. Up to 50 epochs, early stopping on stratified internal validation AUC (patience = 8). Source training itself uses the same architecture (2-layer bidirectional LSTM, hidden_size = 128, dropout 0.2, LayerNorm) trained for up to 100 epochs, patience 10, `lr = 1e-3`.

After both training and fine-tuning, the LSTM logits are recalibrated by **Platt scaling with a single scalar temperature** `T`, fit by L-BFGS on the BCE loss on the held-out validation fold and stored alongside the model state in the checkpoint. Evaluation applies `sigmoid(logits / T)` so that Brier scores remain comparable across paradigms despite the output-distribution shifts caused by fine-tuning. We did not test partial fine-tuning with `last_k_layers=2` (i.e. unfreezing both LSTM layers) because, with only two recurrent layers in total, that is essentially full-network fine-tuning under another name.

### 3. Dataset sizes used at every stage

| Step                         | n source              | n target              |
| ---------------------------- | --------------------- | --------------------- |
| Source training (Baseline)   | 4,012 (70% of `D_V`)  | —                     |
| Source held-out (Baseline)   | 1,719 (30% of `D_V`)  | —                     |
| Direct training              | —                     | 100 (`D_E` − 48)      |
| Fine-tuning training         | —                     | 100 (`D_E` − 48)      |
| Target held-out (Direct / Zero-Shot / Fine-Tuning) | — | 48 (fixed across seeds) |

The target test size is **fixed at 48** rather than 30% so that all four paradigms are scored on samples of identical size in every seed, making the seed-to-seed AUC variance directly comparable across paradigms. The 100/48 train/test split corresponds to ≈ 68%/32%, very close to a standard 70/30 partition.

For deep models, the 100-patient target training set is further split internally 80/20 (stratified) into a fine-tuning fold (80 patients) and a validation fold (20 patients) used for early stopping and temperature calibration. The 48-patient test set is never seen during training or calibration.

The small target training fold (~80 patients after the internal split) is the central constraint: it is what we are trying to compensate for with transfer learning, and the fact that fine-tuning does not help is the main negative result of the paper.

### 4. Robustness

All AUC numbers in Table 2 are reported as `mean ± std` over **100 seeds**. Each seed re-randomizes:

- the source 70/30 split,
- the target stratified split (with the fixed 48-patient test set),
- the internal 80/20 train/validation split (LSTM only),
- model initialization (`random_state` for sklearn, `seed` for XGBoost, `torch.manual_seed` for the LSTM).

This is what gives non-trivial standard deviations on `D_E` (e.g. `0.67 ± 0.07` for RF Direct): the small target cohort is genuinely sensitive to which 48 patients land in the test set. A single 70/30 split would have produced overconfident point estimates.

### 5. SHAP analysis

Figure 1 reports normalized mean `|SHAP|` per feature, computed independently on each cohort with a Random Forest trained on that cohort (not the source model evaluated on the target). The goal is to characterize *what each cohort's mortality signal looks like in isolation* — not to diagnose transfer failure (the AUC table does that). For each variable we sum the contributions of its four temporal aggregates (mean, sd, min, max) so that the figure stays at the level of physiological variables rather than 76 individual columns.

---

## Reproducibility

- **Seeds** — the 100 seeds are deterministic (drawn from `np.random.RandomState(42)`).
- **Software stack** — Python 3.11, polars 1.x, scikit-learn 1.5, xgboost 2.x, shap 0.46, torch 2.x.
- **Hardware** — the classical pipeline runs on CPU in a few minutes per seed; the LSTM paradigms used a single NVIDIA RTX A5000 (CUDA 12).
- **Data layer** — patient data come from the Toulouse University Hospital ICCA system and cannot be released. To re-run the pipeline on another EHR, only `load_cohorts` needs to be reimplemented; the schema is documented in its docstring.

---

## Citation

```bibtex
@inproceedings{poette2026transfer,
  title     = {When More Data is Not Better: Physiological Drift Explains
               Transfer Learning Failure in Rare ICU Populations},
  author    = {Poette, Michael and Mouysset, Sandrine and Ruiz, Daniel and
               Alliot, Jean-Marc and Vardon, Fanny and Minville, Vincent},
  booktitle = {Artificial Intelligence in Medicine -- Proceedings of the
               24th International Conference on AI in Medicine (AIME 2026)},
  year      = {2026},
  publisher = {Springer},
  address   = {Ottawa, Canada},
}
```

## Acknowledgments

This work was supported by the Occitanie region (France) as part of the *IA pour la Santé* programme.

## Contact

Michael Poette — Toulouse University Hospital / RESTORE (Inserm UMR1301) / IRIT (CNRS UMR5505).
