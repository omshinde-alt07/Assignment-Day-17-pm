# NumPy Interview + AI Task

## Part C --- Interview Ready

### Q1. Performance Problem (Loops vs Vectorization)

#### Original Code

``` python
result = []
for i in range(len(data)):
    for j in range(len(data[0])):
        result.append(data[i][j] ** 2 + 2 * data[i][j] + 1)

result = np.array(result).reshape(data.shape)
```

#### Why It Is Slow

This code is slow because:

1.  **Python loops are slow** compared to NumPy operations written in
    optimized C.
2.  Each iteration executes Python bytecode, which adds overhead.
3.  Appending to a Python list repeatedly also adds memory overhead.
4.  NumPy is designed for **vectorized operations** that apply
    calculations to entire arrays at once.

The expression itself is simply:

\[(x + 1)\^2 = x\^2 + 2x + 1\]

So we can compute it directly using NumPy.

#### Vectorized Solution

``` python
result = data**2 + 2*data + 1
```

or equivalently

``` python
result = (data + 1) ** 2
```

#### Speedup Estimate

For a **1000 × 1000 matrix (1,000,000 elements)**:

-   Python loops: \~1--2 seconds
-   NumPy vectorized operation: \~0.01--0.02 seconds

Estimated speedup:

**50× -- 200× faster** depending on hardware.

------------------------------------------------------------------------

## Q2 --- k Nearest Neighbors (NumPy Only)

``` python
import numpy as np

def k_nearest(data: np.ndarray, point: np.ndarray, k: int) -> np.ndarray:
    distances = np.linalg.norm(data - point, axis=1)
    return np.argsort(distances)[:k]
```

### Explanation

1.  `data - point` uses **broadcasting** to subtract the point from all
    rows.
2.  `np.linalg.norm(..., axis=1)` computes Euclidean distance.
3.  `np.argsort()` sorts indices by distance.
4.  First `k` indices correspond to the nearest neighbors.

------------------------------------------------------------------------

## Q3 --- Debugging Column Normalization

### Original Code

``` python
data = np.random.randn(100, 5)
means = data.mean(axis=1)     # Line A
stds = data.std(axis=1)       # Line B
normalized = (data - means) / stds  # Line C
```

### Bug 1 --- Wrong Axis

`axis=1` computes **row means**, but we want **column means**.

Correct:

``` python
axis=0
```

------------------------------------------------------------------------

### Bug 2 --- Wrong Axis for Standard Deviation

Same issue: standard deviation must be computed **per column**.

Correct:

``` python
axis=0
```

------------------------------------------------------------------------

### Bug 3 --- Broadcasting Shape Mismatch

`means` and `stds` should broadcast across rows.

To ensure correct broadcasting we use:

    keepdims=True

This keeps shape `(1,5)` instead of `(5,)`.

------------------------------------------------------------------------

### Correct Version

``` python
data = np.random.randn(100,5)

means = data.mean(axis=0, keepdims=True)
stds = data.std(axis=0, keepdims=True)

normalized = (data - means) / stds
```

This correctly performs **column-wise standardization**.

------------------------------------------------------------------------

# Part D --- AI Augmented Task

## 1. Prompt Used

    Write a NumPy function that performs IQR-based outlier detection on each column of a 2D array, replacing outliers with the column median. The implementation must be vectorized and operate column-wise.

------------------------------------------------------------------------

## 2. AI Generated Code

``` python
import numpy as np

def replace_outliers_iqr(X):

    Q1 = np.percentile(X, 25, axis=0)
    Q3 = np.percentile(X, 75, axis=0)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    medians = np.median(X, axis=0)

    mask = (X < lower) | (X > upper)

    X_clean = X.copy()
    X_clean[mask] = np.take(medians, np.where(mask)[1])

    return X_clean
```

------------------------------------------------------------------------

## 3. Critical Evaluation (≈150 words)

The implementation correctly computes the interquartile range using
`np.percentile` with `axis=0`, ensuring that Q1 and Q3 are calculated
per column. The lower and upper bounds are also computed column-wise,
which is the correct approach for column-based outlier detection. The
algorithm creates a boolean mask identifying values outside the IQR
limits and replaces those values with the column median.

The function avoids modifying the original dataset by creating a copy
(`X_clean = X.copy()`), which is good practice. Replacement uses
advanced indexing combined with `np.take` to map each outlier to its
corresponding column median, ensuring correctness even when multiple
columns contain outliers.

The approach is largely vectorized and does not explicitly loop through
columns, which maintains NumPy efficiency. One improvement could be
simplifying the replacement logic using broadcasting rather than
`np.take`. Additionally, testing with synthetic data containing extreme
values confirms that outliers are properly replaced with column medians.
