# PS0 Part A: 8 Pen Questions' Solutions

Solutions to the 8 pen-and-paper questions (neural networks, gradient descent, loss functions and basic ideas of machine learning) are submitted in [solutions.md](./solutions.md).



# PS0 Part B: CIFAR-100 Hyperparameter Tuning

## Result

| | Value |
|---|---|
| Baseline validation accuracy | 0.5669 |
| Best validation accuracy (run 20) | **0.6271** |
| **Final test accuracy (evaluated once, Step 7)** | **0.6318** |

Setup: 20 CIFAR-100 classes, about 4,000 training images, 15% held out for validation, seed 42, T4 GPU on Colab. All numbers below come from the notebook's own results table (Step 6, 20 runs).

### Final configuration

| Setting | Baseline | Final |
|---|---|---|
| learning_rate | 0.001 | 0.001 |
| batch_size | 64 | **32** |
| optimizer | adam | adam |
| dropout | 0.25 | **0.05** |
| l2 | 0.0 | 0.0 |
| base_filters | 32 | **64** |
| num_blocks | 3 | 3 |
| dense_units | 256 | 256 |
| augment | False | **True** |
| use_lr_schedule | False | **True** |
| epochs / patience | 30 / 6 | 30 / 6 |

### Per-class test accuracy (final model)

- Hardest: squirrel 0.17, snail 0.36, lizard 0.39, bowl 0.39, shark 0.43
- Easiest: rose 0.79, forest 0.85, keyboard 0.86, skyscraper 0.86, orange 0.89

## Experiment log (all 20 runs)

One hyperparameter was changed at a time. Values are taken at the best epoch. Unlisted settings are at the baseline values (lr 0.001, adam, l2 0, dense 256).

| Run | Change | batch | dropout | filters | blocks | augment | LR sched | train | val | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Baseline | 64 | 0.25 | 32 | 3 | no | no | 0.7187 | 0.5669 | 0.152 |
| 2 | + augmentation | 64 | 0.25 | 32 | 3 | yes | no | 0.5718 | 0.5084 | 0.063 |
| 3 | + learning rate 0.003 | 64 | 0.25 | 32 | 3 | yes | no | 0.4819 | 0.4264 | 0.055 |
| 4 | + LR schedule (lr 0.003) | 64 | 0.25 | 32 | 3 | yes | yes | 0.4686 | 0.4565 | 0.012 |
| 5 | + epochs 60, patience 10 | 64 | 0.25 | 32 | 3 | yes | yes | 0.4937 | 0.4916 | 0.002 |
| 6 | lr 0.001, base_filters 64 | 64 | 0.25 | 64 | 3 | yes | no | 0.5981 | 0.5368 | 0.061 |
| 7 | Repeat of run 6 | 64 | 0.25 | 64 | 3 | yes | no | 0.6216 | 0.5418 | 0.080 |
| 8 | + LR schedule (lr 0.001) | 64 | 0.25 | 64 | 3 | yes | yes | 0.5588 | 0.5268 | 0.032 |
| 9 | dropout 0.1 | 64 | 0.1 | 64 | 3 | yes | yes | 0.6682 | 0.5886 | 0.080 |
| 10 | 4 blocks | 64 | 0.25 | 64 | 4 | yes | yes | 0.5591 | 0.5251 | 0.034 |
| 11 | dropout 0.4 | 64 | 0.4 | 64 | 3 | yes | yes | 0.4329 | 0.4164 | 0.017 |
| 12 | 4 blocks, dropout 0.2 | 64 | 0.2 | 64 | 4 | yes | yes | 0.6709 | 0.5753 | 0.096 |
| 13 | batch size 32 | 32 | 0.25 | 64 | 3 | yes | yes | 0.5860 | 0.5936 | -0.008 |
| 14 | dense_units 512 | 32 | 0.25 | 64 | 3 | yes | yes | 0.6205 | 0.5635 | 0.057 |
| 15 | 4 blocks | 32 | 0.25 | 64 | 4 | yes | yes | 0.5618 | 0.5452 | 0.017 |
| 16 | Repeat of run 13 | 32 | 0.25 | 64 | 3 | yes | yes | 0.5827 | 0.5619 | 0.021 |
| 17 | dropout 0.1 | 32 | 0.1 | 64 | 3 | yes | yes | 0.6862 | 0.6037 | 0.083 |
| 18 | dropout 0.1, 4 blocks | 32 | 0.1 | 64 | 4 | yes | yes | 0.7328 | 0.6221 | 0.111 |
| 19 | dropout 0.15, 4 blocks | 32 | 0.15 | 64 | 4 | yes | yes | 0.6588 | 0.5920 | 0.067 |
| **20** | **dropout 0.05** | 32 | 0.05 | 64 | 3 | yes | yes | 0.7490 | **0.6271** | 0.122 |

### How noisy are the results?
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- The validation set has only about 600 images, and each run starts from a different random state.
- Repeating a configuration gave 0.5368 and 0.5418 (runs 6 and 7) and 0.5936 and 0.5619 (runs 13 and 16), so repeats differ by about 0.5-3 points.
- The unchanged baseline was measured in three separate Colab sessions and gave 0.4950, 0.5268 and 0.5669, a spread of about 7 points.
- Differences below about 3 points are therefore treated as noise, and conclusions rely on consistent trends across several runs.

## Reflection questions

**1. Which single change gave the biggest improvement? Why?**
Two changes stand out. Batch size 64 to 32 raised validation accuracy from 0.5268 to 0.5936 (about 5 points on average over its two runs, 0.5936 and 0.5619), because the model does twice as many weight updates per epoch within the fixed 30 epochs and the smaller batches add mild noise that regularises. Dropout 0.25 to 0.1 gave +6 points at batch 64 (0.5268 to 0.5886) and about +2.6 points at batch 32, because augmentation plus dropout 0.25 was over-regularising: train accuracy was only 0.56-0.59 with a gap near 0.03. Taking dropout down to 0.05 added a further 2 points (0.6037 to 0.6271), which is within noise. Overall, validation accuracy rose from 0.5669 to 0.6271.

**2. Did any change make results worse? What does that teach?**
Yes. Learning rate 0.003 cost about 8 points (0.5084 to 0.4264) and made the validation curve very noisy. Dropout 0.4 cost about 11 points (0.5268 to 0.4164) by underfitting. Augmentation alone lowered accuracy by about 6 points (0.5669 to 0.5084), although it shrank the gap from 0.152 to 0.063: it fights overfitting but makes training harder, so it needs more capacity and less dropout to pay off. Extra conv blocks and a wider dense layer gave no gain. The lesson is that every regulariser has a cost, settings interact, and bigger or deeper is not automatically better under a fixed training budget.

**3. When was the model overfitting the most?**
The baseline had the largest gap (0.152; train 0.7187, validation 0.5669). Among the tuned runs, the lowest-dropout ones had the largest gaps (0.122 for run 20 and 0.111 for run 18), with validation loss flattening near 1.2 while train loss kept falling. The most regularised runs (dropout 0.4, or schedule at lr 0.003) had gaps near 0 but were underfitting.

**4. How different were validation and test accuracy? What would a very large difference mean?**
Validation was 0.6271 and test was 0.6318, a difference of about 0.5 points, so the tuning did not overfit the validation set. A very large difference (for example, test 5-10 points lower) would mean that the hyperparameters had been tuned to the validation images through many repeated comparisons, or that the validation and test data come from different distributions.

**5. With two more hours, what would be tried next?**
- Increase the training data: raise `TRAIN_POOL` toward 50,000 and use all 100 classes. The plateau near 0.60-0.63 with a widening gap points to a data limit.
- Stronger augmentation (random crops, cutout, mixup) together with a small `l2` or label smoothing, to reduce the gap without starving the model.
- Transfer learning from a model pretrained on ImageNet.
- Repeat each important configuration over several seeds, or use cross-validation, so that comparisons are not decided by noise on a 600-image validation set.
