# PS1: Supervised vs. Unsupervised Image Learning

Complete code, experiment logs, and prediction files are organized in the `ps1/` folder:

* **Task A (Supervised):** `PS1_TASK-A_cats_vs_dogs_.ipynb`, `TASK-A_experiment_log.csv`, `TASK-A_predictions_cnn.csv`, `TASK-A_predictions_transfer.csv`

* **Task B (Unsupervised):** `PS1_TASK-B_mnist_clustering.ipynb`, `TASK-B_experiment_log.csv`, `TASK-B_cluster_assignments.csv`

---

# PS1 Task A: Cats vs. Dogs (Supervised Learning)

## Result

| Metric | Value |
| ----- | ----- |
| Baseline custom CNN validation accuracy (Run 1) | `0.7640` (`76.40%`) |
| Best custom CNN validation accuracy (Run 7) | **`0.7920` (`79.20%`)** |
| Best MobileNetV2 transfer validation accuracy (Run 5) | **`0.9900` (`99.00%`)** |
| **Final test accuracy: Best Custom CNN (Step 8, evaluated once)** | **`0.7480` (`74.80%`)** |
| **Final test accuracy: Best MobileNetV2 (Step 8, evaluated once)** | **`0.9820` (`98.20%`)** |

Setup: `cats_and_dogs_filtered` dataset (`160 x 160` RGB images, binary labels `cat (0)` and `dog (1)`), `2,000` training images (1,000 per class), `500` validation images and `500` test images (250 per class each; the original `1,000` validation images were split once into validation and test with `SEED = 42`), GPU runtime. Full run-by-run metrics and test predictions are stored in `TASK-A_experiment_log.csv`, `TASK-A_predictions_cnn.csv` and `TASK-A_predictions_transfer.csv`.

### Model Configurations (Baseline vs. Best CNN vs. Transfer)

| Setting | Baseline Custom CNN (Run 1) | Best Custom CNN (Run 7) | MobileNetV2 Transfer (Run 5) |
| ----- | ----- | ----- | ----- |
| `learning_rate` | `0.001` | `0.001` | `0.001` (Phase 1) / `1e-5` (Phase 2) |
| `batch_size` | `32` | `32` | `32` |
| `optimizer` | `adam` | `adam` | `adam` |
| `dropout` | `0.25` | `0.50` | `0.20` |
| `l2` | `0.0` | `0.0` | n/a |
| `base_filters` / `num_blocks` | `32` / `3` | `32` / `3` | ImageNet MobileNetV2 backbone |
| `dense_units` | `128` | `128` | GlobalAvgPool + 1-unit sigmoid |
| `augment` | `False` | `True` (flip, rotation `0.1`, zoom `0.1`) | `True` (flip, rotation `0.1`, zoom `0.1`) |
| `use_lr_schedule` | `False` | `False` | `False` |
| `fine_tune_layers` | n/a | n/a | `30` (after a frozen-base phase) |
| `epochs` / `patience` | `30` / `6` | `30` / `6` | `10 + 10` / `4` |

### Final Test Set Evaluation (`Step 8`, evaluated once on 500 images)

| Model | Accuracy | Precision (`dog`) | Recall (`dog`) | $F_1$ (`dog`) | Confusion Matrix (`TN / FP / FN / TP`) |
| ----- | ----- | ----- | ----- | ----- | ----- |
| Best Custom CNN | **`0.7480`** | `0.7480` | `0.7480` | `0.7480` | `187 / 63 / 63 / 187` |
| Best Transfer Learning (MobileNetV2) | **`0.9820`** | `0.9879` | `0.9760` | `0.9819` | `247 / 3 / 6 / 244` |

## Experiment Log (`TASK-A_experiment_log.csv`: All 7 Runs)

One hyperparameter was changed at a time, tracking validation accuracy at the best checkpoint and the generalization gap (`train_acc - val_acc`):

| Run | Kind | Change / Notes | `train_acc` | `val_acc` | `gap` | Best Epoch |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| 1 | `cnn` | Baseline custom CNN, nothing tuned | `0.9935` | `0.7640` | `+0.2295` | 16 |
| 2 | `cnn` | Turned on data augmentation | `0.7965` | `0.7760` | `+0.0205` | 22 |
| 3 | `cnn` | Augment + 64 base filters (more capacity) | `0.8050` | `0.7640` | `+0.0410` | 26 |
| 4 | `transfer` | MobileNetV2, frozen base (feature extraction) | `0.9615` | `0.9880` | `-0.0265` | 5 |
| **5** | **`transfer`** | **Frozen base, then fine-tune last 30 layers** | **`0.9735`** | **`0.9900`** | **`-0.0165`** | **13** |
| 6 | `cnn` | Augment + longer training (50 epochs, patience 10) | `0.8070` | `0.7740` | `+0.0330` | 25 |
| **7** | **`cnn`** | **Augment + dropout `0.5`** | **`0.7850`** | **`0.7920`** | **`-0.0070`** | **27** |

### Observations (Task A)

* **Severe overfitting without regularization:** The baseline CNN (Run 1) memorized the `2,000` training images (`99.35%` train vs. `76.40%` val, a `+0.2295` generalization gap). Turning on data augmentation (Run 2) cut the gap to `+0.0205`, but validation accuracy rose only slightly (`+1.2` points, to `77.60%`).

* **Best custom CNN (Run 7):** Augmentation plus dropout `0.5` gave `79.20%` validation accuracy and `74.80%` test accuracy (`374 / 500` correct). It was still improving at epoch 27 of a 30-epoch cap, so it was probably undertrained. With only `500` validation images, one standard error is about `1.9` points, so the differences between the custom-CNN runs (`76.4%` to `79.2%`) are small and their ranking should not be over-interpreted. The `4.4`-point drop from validation to test is consistent with the best run being chosen on validation.

* **Impact of transfer learning (Runs 4 and 5):** Freezing an ImageNet-pretrained MobileNetV2 backbone (Run 4) already reached `98.80%` validation accuracy. Fine-tuning the last 30 layers at a low learning rate (`1e-5`, Run 5) reached `99.00%` validation (a gain of one image) and `98.20%` final test accuracy (`491 / 500` correct, `3` false positives and `6` false negatives). The fine-tuning gain is within noise. Training accuracy is below validation accuracy for the transfer runs (negative gap) because training uses augmentation and dropout while validation does not.

---

# PS1 Task B: MNIST Handwritten Digits (Unsupervised Learning)

## Result

| Metric | Baseline (Run 1, 784D) | Best Model (Run 3, PCA 30D) | 
| ----- | ----- | ----- | 
| Label-free Silhouette (`sil_common`, 50D shared space) | `0.0843` | **`0.0886`** | 
| Own-space Silhouette (`sil_own`) | `0.0585` | `0.1072` | 
| Inertia ($J$, own space) | `389,395.2` | `252,681.8` | 
| Runtime (seconds) | `14.28s` | **`2.01s`** | 
| **Adjusted Rand Index (ARI, Step 8)** | `0.3791` | **`0.3860`** | 
| **Normalized Mutual Information (NMI, Step 8)** | `0.5017` | **`0.5160`** | 
| **Cluster Purity (Step 8)** | `0.5887` | **`0.6009`** | 
| **Hungarian Matched Accuracy (Step 8)** | `0.5374` (`53.74%`) | **`0.5531` (`55.31%`)** | 

Setup: `10,000` unlabeled MNIST grayscale images (`28 × 28` flattened to `784D` vectors scaled to `[0, 1]`), `K = 10` clusters, `SEED = 42`, standard CPU runtime. Ground-truth labels (`y_hidden`) were locked away until Step 8; model selection relied strictly on `sil_common` measured in a fixed 50D PCA space (`X_common`, retaining `83.2%` of variance) so runs with different input dimensions could be compared without label leakage. Full logs and per-sample cluster assignments are saved in `TASK-B_experiment_log.csv` and `TASK-B_cluster_assignments.csv`.

### Final Configuration

| Setting | Baseline (Run 1) | Best Model (Run 3) | 
| ----- | ----- | ----- | 
| `k` | `10` | `10` | 
| `pca_components` | `None` (raw `784D`) | **`30`** (`74.0%` variance kept) | 
| `init` | `k-means++` | `k-means++` | 
| `n_init` | `10` | `10` | 
| `max_iter` | `300` | `300` | 

### Per-Cluster Digit Breakdown (Run 3 — Best Model)

* **Cleanest clusters:** Digit **`0`** (`93.5%` of Cluster 7, `737 / 788`), digit **`2`** (`90.5%` of Cluster 2, `693 / 766`), and digit **`6`** (`89.1%` of Cluster 4, `648 / 727`).

* **Overlapping / merged digits:**

  * **`4`, `9`, and `7`** heavily overlapped across **Cluster 3** (`543` fours, `525` nines, `270` sevens; dominant `4` at `37.1%`) and **Cluster 8** (`639` sevens, `404` nines, `307` fours; dominant `7` at `43.4%`).

  * **`3`, `5`, and `8`** mixed across **Cluster 1** (`712` threes, `289` fives, `108` eights; dominant `3` at `58.6%`), **Cluster 5** (`641` eights, `163` fives, `126` threes; dominant `8` at `64.2%`), and **Cluster 6** (`266` fives, `241` sixes, `163` zeros; dominant `5` at `30.2%`).

  * **`1`** split into two slant-based clusters: **Cluster 0** (`488` ones, `62.3%`) and **Cluster 9** (`642` ones, `71.0%`).

## Experiment Log (`TASK-B_experiment_log.csv` — All 8 Runs)

One setting was varied at a time (`k = 10`, `init = k-means++`, `max_iter = 300`). `sil_own` and `inertia` depend on the feature dimensionality of each run and are not directly comparable across different PCA sizes; `sil_common` is used for label-free model selection, and ground-truth metrics (`ARI`, `NMI`, `Purity`, `Matched Acc`) were computed once in Step 8 after tuning concluded.

| Run | Notes | PCA | Var Kept | `n_init` | Inertia | `sil_own` | `sil_common` | Time | ARI | NMI | Purity | Matched Acc | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| 1 | Baseline K-Means (K=10, raw 784D pixels) | None (784D) | `1.000` | 10 | `389,395.2` | `0.0585` | `0.0843` | `14.28s` | `0.3791` | `0.5017` | `0.5887` | `0.5374` | 
| 2 | Exp 2: PCA 50 components before K-Means | 50 | `0.832` | 10 | `300,663.6` | `0.0851` | `0.0851` | `2.04s` | `0.3838` | `0.5037` | `0.5921` | `0.5378` | 
| **3** | **Exp 3: PCA 30 components before K-Means** | **30** | **`0.740`** | **10** | **`252,681.8`** | **`0.1072`** | **`0.0886`** | **`2.01s`** | **`0.3860`** | **`0.5160`** | **`0.6009`** | **`0.5531`** | 
| 4 | Exp 4: PCA 15 components before K-Means | 15 | `0.589` | 10 | `175,583.2` | `0.1374` | `0.0843` | `1.54s` | `0.3672` | `0.4871` | `0.5822` | `0.5338` | 
| 5 | Exp 5: PCA 10 components before K-Means | 10 | `0.497` | 10 | `130,509.4` | `0.1672` | `0.0861` | `1.47s` | `0.3554` | `0.4799` | `0.5804` | `0.5312` | 
| 6 | Exp 6: PCA 50 components + 25 restarts | 50 | `0.832` | 25 | `300,612.7` | `0.0847` | `0.0847` | `5.05s` | `0.3811` | `0.5014` | `0.5917` | `0.5455` | 
| 7 | Exp 7: PCA 40 components + 25 restarts | 40 | `0.794` | 25 | `281,031.8` | `0.0915` | `0.0848` | `2.63s` | `0.3804` | `0.5002` | `0.5915` | `0.5457` | 
| 8 | Exp 8: PCA 10 components + 30 restarts | 10 | `0.497` | 30 | `130,507.3` | `0.1673` | `0.0861` | `1.98s` | `0.3571` | `0.4810` | `0.5823` | `0.5333` | 

### Observations & Limitations (Task B)

* **Elbow & Silhouette sweep ($K = 2 \dots 15$):** On `X_common`, Inertia decreased smoothly without a sharp elbow, and Silhouette peaked at $K = 2$ rather than $K = 10$ because handwritten digits form overlapping, non-spherical manifolds in pixel space. $K = 10$ was retained to match the 10 digit categories.

* **Why `sil_own` vs. `sil_common` matters:** Compressing to `10` PCA components inflated `sil_own` to `0.1673` simply because Euclidean distances shrink in lower dimensions, even though true clustering quality degraded (`ARI` dropped to `0.3554`). Measuring `sil_common` in the fixed 50D space correctly identified **Run 3** (`PCA = 30`) as best without touching labels.

* **2D Projections (Step 7):** Linear 2D PCA showed heavy overlap across cluster centers, whereas non-linear 2D $t$-SNE revealed distinct digit manifolds and confirmed why visually similar digits (`4/7/9` and `3/5/8`) share boundaries.

---

# Synthesis & Reflection: Task A vs. Task B

| Dimension | Task A: Supervised (Cats vs. Dogs) | Task B: Unsupervised (MNIST Digits) | 
| ----- | ----- | ----- | 
| Labels during training | Used to minimize Binary Cross-Entropy | Never used (`y_hidden` locked until Step 8) | 
| Models | Custom CNN from scratch (`74.80%` test acc), MobileNetV2 transfer (`98.20%` test acc) | $K$-Means (+ PCA denoising, `55.31%` matched acc), projected with PCA & $t$-SNE | 
| Output | Probability $P(\text{dog})$ and class $\hat{y} \in \{0, 1\}$ | Cluster ID $c_i \in \{0 \dots 9\}$ | 
| Model selection | Validation accuracy / loss (`500` val images) | Label-free Silhouette in a common 50D space (`sil_common`) | 
| Final evaluation | Accuracy (`74.80%` / `98.20%`), Precision, Recall, $F_1$, Confusion Matrix (`500` test images) | ARI (`0.3860`), NMI (`0.5160`), Purity (`0.6009`), Hungarian Matched Accuracy (`55.31%`) | 

**Key Takeaways:**

1. **PCA to 30 components (Task B):** Run 3 gave the highest label-free `sil_common` (`0.0886` vs. `0.0843` for the raw 784D baseline) and also the highest ARI, NMI, purity and matched accuracy (ARI `0.3791` $\rightarrow$ `0.3860`, matched accuracy `53.74%` $\rightarrow$ `55.31%`). The improvement is small (ARI +`0.007`) and may be within random-seed variation, so the clearest benefit is speed (`14.28s` $\rightarrow$ `2.01s`, about `7x`). A likely explanation is that moderate PCA removes pixel noise, but this was not tested directly. Compressing to `10`-`15` components gave lower ARI, NMI, purity and matched accuracy than the baseline, even though `sil_common` stayed about the same.

2. **Pretrained representations vs. raw features (Task A):** Training a small CNN from scratch on `2,000` images overfit heavily (`+0.2295` gap in Run 1) and reached only `74.80%` test accuracy even after augmentation and dropout (Run 7). MobileNetV2 reused general visual features learned from `1.4M` ImageNet images and reached **`98.20%`** test accuracy (`491 / 500` correct) after feature extraction and low-learning-rate fine-tuning.

3. **Supervised vs. unsupervised trade-off:** Supervised models achieve high accuracy (`98.20%`) because gradients directly align decision boundaries with human labels. Without labels, $K$-Means groups purely by Euclidean geometry in pixel/PCA space, making `55.31%` matched accuracy and confusion among geometrically similar digits (`4/7/9`, `3/5/8`) an expected structural limitation rather than a bug.