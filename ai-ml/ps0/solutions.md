# PS0 Part A: ML as You Need It, Solutions

## 1. Neural Networks

### Problem 1

The target is a triangle with bends at x = 0, 1, 2:

f(x) = ReLU(x) − 2·ReLU(x − 1) + ReLU(x − 2)

| Network | Correct? | Justification |
|---|---|---|
| (A) | No | Biases 0, 1, 2 put the bends at x = 0, −1, −2, not 0, 1, 2. For example y(−1) = 1 but f(−1) = 0. |
| (B) | **Yes** | Biases 0, −1, −2 put the bends at 0, 1, 2, and output weights 1, −2, 1 give exactly the formula above. |
| (C) | No | Output weights 1, −1, 1 give y = x − 1 for x ≥ 2, so the output keeps growing instead of returning to 0. |
| (D) | **Yes** | 0.5·ReLU(2x) − ReLU(2x − 2) + 0.5·ReLU(2x − 4) = ReLU(x) − 2·ReLU(x − 1) + ReLU(x − 2), the same function as (B). |

**Answer: (B) and (D).**

### Problem 2

h = φ(2x + 1), y = −3h + 4.

**(a)** With φ the identity: y = −3(2x + 1) + 4 = −6x + 1. So **a = −6, b = 1**. The two layers compose into a single linear map.

**(b)** With φ = ReLU:

| x | 2x + 1 | h | y (ReLU network) | y (line from (a)) |
|---|---|---|---|---|
| −1 | −1 | 0 | 4 | 7 |
| 0 | 1 | 1 | 1 | 1 |
| 1 | 3 | 3 | −5 | −5 |

The outputs agree at x = 0 and x = 1 but differ at x = −1.

**(c)** The outputs are identical when 2x + 1 ≥ 0, i.e. **x ≥ −1/2**. For x < −1/2, h = 0, so the ReLU network outputs the constant y = 4, while the line keeps rising (−6x + 1 > 4).

**(d)** Without a nonlinear activation, stacked layers compose into one linear map, so depth adds no expressive power.

## 2. Gradient Descent

### Problem 3

**(a)** L(w) = w², so L′(w) = 2w and

w_{t+1} = w_t − η · 2w_t = (1 − 2η) w_t.

**(b)** Starting from w₀ = 4, the factor 1 − 2η decides each plot:

| η | Factor 1 − 2η | Behaviour | Plot |
|---|---|---|---|
| 0.1 | 0.8 | slow smooth decay (4, 3.2, 2.56, …) | **(ii)** |
| 0.5 | 0 | jumps to 0 at t = 1 and stays there | **(iv)** |
| 1.0 | −1 | alternates 4, −4, 4, −4, … | **(iii)** |
| 1.1 | −1.2 | alternates with growing size (4, −4.8, 5.76, −6.9, 8.3, −9.95) | **(i)** |

**(c)** η = 0.1 and η = 0.5 converge to 0. In general w_t → 0 when |1 − 2η| < 1, i.e. **0 < η < 1**.

**(d)** With η = 1 the update is w → −w. Each step overshoots the minimum and lands at the same distance on the other side, so w bounces between 4 and −4 forever.

### Problem 4

Data: (1, 2) and (3, 4). Start at w = 0, b = 0, with η = 0.05.

**(a)** Residuals wxᵢ + b − yᵢ are −2 and −4, so L(0, 0) = ½(4 + 16) = **10**.

**(b)** ∂L/∂w = (−2)(1) + (−4)(3) = **−14**, and ∂L/∂b = −2 + (−4) = **−6**.

**(c)** w = 0 − 0.05(−14) = **0.7**, and b = 0 − 0.05(−6) = **0.3**.

**(d)** Predictions are now 1.0 and 2.4, so the residuals are −1 and −1.6, and L = ½(1 + 2.56) = **1.78**. This is less than 10, so the loss decreased.

Adding the gradient instead gives w = −0.7, b = −0.3, predictions −1.0 and −2.4, residuals −3 and −6.4, and L = ½(9 + 40.96) = 24.98. The loss increases, because the step moves uphill (gradient ascent).

## 3. Loss Functions

### Problem 5

**(a)** **Curve 1 (solid) is the squared error** r²: it is the smooth parabola, flatter than |r| for |r| < 1 and steeper beyond. **Curve 2 (dashed) is the absolute error** |r|: it is the V shape with straight sides. The two curves cross at |r| = 1.

**(b)** The constant minimising the mean squared error is the mean: (1 + 2 + 3 + 4 + 100) / 5 = **22**. The constant minimising the mean absolute error is the median: **3**.

**(c)** The squared error is more sensitive to the outlier 100. Its curve grows quadratically, so a large residual is penalised far more than a small one, and the single point 100 dominates the loss and drags the best constant up to 22. The absolute error grows only linearly, so the outlier counts proportionally and the median stays at 3.

### Problem 6

| | Patient 1 | Patient 2 | Patient 3 |
|---|---|---|---|
| Model A, p | 0.51 | 0.51 | 0.51 |
| Model B, p | 0.99 | 0.99 | 0.49 |

**(a)** Model A predicts "disease" for all three (0.51 ≥ 0.5): accuracy **3/3 = 100%**. Model B misses Patient 3 (0.49 < 0.5): accuracy **2/3 ≈ 66.7%**.

**(b)** Model A: (0.673 + 0.673 + 0.673) / 3 = **0.673**. Model B: (0.010 + 0.010 + 0.713) / 3 ≈ **0.244**.

**(c)** Model A has the higher accuracy, and Model B has the lower loss. Accuracy only checks which side of 0.5 each prediction falls on, while cross-entropy rewards confident, well-calibrated probabilities. Model A is barely right every time, whereas Model B is very confident on two patients and only narrowly wrong on the third.

**(d)** The loss is −ln 0 = **∞**. A confidently wrong prediction is penalised without bound, which is why predicted probabilities are usually clipped away from exactly 0 and 1.

## 4. Basic Ideas of Machine Learning

### Problem 7

**(a)** Choose **degree 4**, where the validation error is lowest (about 3). The degree with the lowest training error (9) is not chosen because training error keeps falling as the model becomes more complex, even once it is just fitting noise. Validation error shows how well the model generalises.

**(b)** **Degree 1 underfits**: it is too simple to capture the pattern, so both training and validation errors are high. **Degree 9 overfits**: it fits the noise in the training data, so training error is near zero but validation error is high.

**(c)** The validation set was used to choose the degree, so the model has been tuned to it and its error is optimistically biased. A third, untouched test set gives an unbiased estimate of performance on new data.

### Problem 8

Points read from the plot: healthy ○ at (0.8, 2.5), (1.5, 2.2), (1, 1), (2, 1.4); ill × at (3, 4.5), (4, 4.2), (3.5, 3), (4.5, 2.8).

**(a)** Lines **(A) and (C)** classify every training point correctly.

- (A) x₁ + x₂ = 5: every ○ has x₁ + x₂ < 5 (3.3, 3.7, 2, 3.4) and every × has x₁ + x₂ > 5 (7.5, 8.2, 6.5, 7.3).
- (C) x₁ = 2.8: every ○ has x₁ ≤ 2 and every × has x₁ ≥ 3.
- (B) x₂ = 3.2 is wrong: the × at (3.5, 3) lies below the line, on the "healthy" side (so does × at (4.5, 2.8)).
- (D) x₂ = x₁ + 1 is wrong: points of both classes lie on both sides of it, so some point is always misclassified. For example, the ○ at (0.8, 2.5) lies above the line together with the × at (3, 4.5), and the × at (4, 4.2) lies below it together with the ○ at (1.5, 2.2).

**(b)** It is **classification** (the label is a category) and **supervised** (every point comes with its label). The **features** are the two measurements x₁ and x₂, and the **label** is healthy or ill.

**(c)** **Parameters** (learned from data): w₁ and b. **Hyperparameters** (set by the programmer): the learning rate η and the number of training epochs.
