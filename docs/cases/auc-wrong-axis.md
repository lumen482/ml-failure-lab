# AUC read from the wrong axis

## Question and prerequisites

Is a ranking metric computed from one score per record for the positive class? A classifier that outputs a probability per class gives a matrix, and averaging that matrix over the wrong axis destroys the ranking. You need basic NumPy indexing (`scores[:, 1]`, `scores.mean(axis=1)`) to follow this example.

## Original synthetic input

Four records with true labels `[0, 0, 1, 1]` and a `(4, 2)` score matrix whose rows sum to 1:

```text
[[0.9, 0.1],
 [0.8, 0.2],
 [0.2, 0.8],
 [0.1, 0.9]]
```

Column 0 is P(class 0) and column 1 is P(class 1). The fixture is perfectly separable, so the positive class has the higher score in every row. No model is trained and no dataset is needed.

## Misleading operation and correction

The misleading report passes `scores.mean(axis=1)` to the AUC function. Because each row sums to 1, every row averages to exactly `0.5`:

```text
[0.5, 0.5, 0.5, 0.5]
```

With identical scores every positive/negative pair is a tie, so AUC is exactly `0.5` -- the value of a random ranker -- even though the classifier is perfect. The number looks like a plausible "no signal" result, and accuracy at a `0.5` threshold still reads 100%, so nothing else contradicts it.

The correction selects the positive-class column first (`scores[:, 1]`):

```text
[0.1, 0.2, 0.8, 0.9]
```

Every positive outranks every negative, so AUC is `1.0`. The AUC here is the rank-based Mann-Whitney form, `(wins + 0.5 * ties) / pairs`, which is why a tie counts as one half.

Averaging the two class columns is only meaningful when the matrix holds several *estimators* of the same quantity (an ensemble), never when it holds per-class probabilities.

## Run and verification

```text
python -m ml_failure_lab run auc-wrong-axis
python -m ml_failure_lab verify auc-wrong-axis --approach bad
python -m ml_failure_lab verify auc-wrong-axis --approach fixed
```

The bad verification exits 1 with `FAIL: Incorrect approach averages the two class columns, so every record ties and AUC is 0.50; the positive-class column gives 1.00.`. The fixed verification exits 0 with `PASS: auc-wrong-axis meets its declared requirement.`: it checks the corrected AUC is `1.0` and that the averaged report still collapses to `0.5`.

## Output

Exact output of `python -m ml_failure_lab run auc-wrong-axis`:

```text
Is AUC computed from a score for the positive class?

approach=bad | auc=0.5 | collapsed_scores=[0.5, 0.5, 0.5, 0.5]
approach=fixed | auc=1.0 | positive_class_scores=[0.1, 0.2, 0.8, 0.9]

Requirement: A ranking metric must be computed from one score per record for the positive class, never from a column average of per-class scores.
The scores are an (n, 2) matrix: column 1 is P(class 1), the positive class. Averaging over axis 1 mixes the two class probabilities, and because they sum to 1 every record collapses to 0.5, so all records tie and AUC is exactly 0.5 -- indistinguishable from random ranking, while accuracy at a 0.5 threshold still looks perfect. Selecting column 1 first preserves the ranking and gives AUC 1.0 for this perfectly separated fixture.

Limit: The fixture is perfectly separable, so the corrected AUC is 1.0 and the gap is maximal; a real model with overlapping scores would show a smaller difference. It shows one wrong axis on a binary matrix, not multiclass averaging or calibration.
```

The `bad` row is the misleading number: an AUC of `0.5` from a model that separates the classes perfectly. The `fixed` row keeps the ranking and reports `1.0`. Both rows come from the same fixture, so the only difference is the axis.

## Limits of this example

The fixture is perfectly separable, which makes the gap maximal (`0.5` vs `1.0`); a real model with overlapping scores shows a smaller difference. It demonstrates one wrong axis on a binary matrix -- it does not cover multiclass averaging, calibration, or the case where the positive class is not the last column.
