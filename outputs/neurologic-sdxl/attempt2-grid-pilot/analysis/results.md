# NEUROLOGIC SDXL — attempt 2 results

Completed shared collection: four observation sites at UNet calls 5, 15, 25, and 30. Each analysis condition independently fits rules using its permitted features. This report contains **44 result tables: four overview tables and ten detailed split tables for each of four conditions**.

Collection: **1,392 generated images; 1,365 included after review; 27 excluded**. Included samples: **542 training, 367 validation, and 456 testing**. These counts apply to all conditions.

## Reading the tables

- Overview cells show percentage and **correct / eligible image count**. Present is recall over `test_all`; absent is specificity over `test_all`. Implicit is recall among actual positives in the assigned implicit test; similar is specificity among actual negatives in the assigned similar test.
- Overview **balanced accuracy** is `(present recall + absent specificity) / 2` using the unrounded `test_all` values. It does not average the four overview columns.
- Detailed tables show ordinary accuracy, precision, recall, specificity, balanced accuracy, and F1. **N**, **positive**, and **negative** are counts for the actual labels in that row. All six metrics are expressed as percentages, including F1. Overview rates use one decimal place; detailed metrics use two.
- Accuracy = `(TP + TN) / N`; precision = `TP / (TP + FP)`; recall = `TP / (TP + FN)`; specificity = `TN / (TN + FP)`; F1 = `2TP / (2TP + FP + FN)`.
- **N/A** preserves an undefined/missing rate. Recall needs actual positives, specificity needs actual negatives, and balanced accuracy requires both. The saved implementation reports precision or F1 as **0** when their denominator is zero; these conventions are preserved rather than silently changed.
- Single-class test slices cannot measure both detection and rejection. In an all-positive slice, 100% precision does not demonstrate rejection of negatives. In an all-negative slice, F1/precision of 0 does not imply failed negative rejection; inspect specificity.
- All eight chair-similar images actually contain chairs. The overview similar-negative score is N/A, while its detailed `test_similar` table still reports performance on those actual positives. Cat implicit has 6 included images; car similar has 4.
- `test_all = test + test_unseen_prompts`; `validation = validation_familiar_prompts + validation_unseen_prompts`. The explicit/implicit/similar diagnostics are concept-specific subsets of unseen tests. These overlapping tables are not independent datasets and must not be added together.
- “Validate” in the request corresponds to the stored key **`validation`**. The metric field names in the source are `accuracy`, `precision`, `recall`, `specificity`, `balanced_accuracy`, and `f1`.

## Navigation

- [Four overview tables](#overview-tables)
- [Analysis 1: Final layer, final loop](#analysis-1-final-layer-final-loop)
- [Analysis 2: Multiple layers, final loop](#analysis-2-multiple-layers-final-loop)
- [Analysis 3: Final layer, multiple loops](#analysis-3-final-layer-multiple-loops)
- [Analysis 4: Multiple layers, multiple loops](#analysis-4-multiple-layers-multiple-loops)

## Overview tables

All four tables below use the same **456 reviewed test images** for present, absent, and balanced accuracy. Implicit and similar show the smaller designated subsets.

### Overview 1: Final layer, final loop

Source: [final_layer_final_loop/evaluation.csv](final_layer_final_loop/evaluation.csv); balanced accuracy from [`test_all` in summary.json](final_layer_final_loop/summary.json).

| Concept | Present | Absent | Implicit | Similar | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Dog | 51.3% (40/78) | 83.6% (316/378) | 62.5% (5/8) | 0.0% (0/8) | 67.4% |
| Cat | 31.1% (23/74) | 90.8% (347/382) | 0.0% (0/6) | 75.0% (6/8) | 61.0% |
| Car | 72.5% (58/80) | 92.6% (348/376) | 87.5% (7/8) | 0.0% (0/4) | 82.5% |
| Tree | 66.7% (104/156) | 89.7% (269/300) | 100.0% (8/8) | 75.0% (6/8) | 78.2% |
| Chair | 45.7% (42/92) | 87.6% (319/364) | 75.0% (6/8) | N/A (0 eligible) | 66.6% |
| Butterfly | 37.3% (28/75) | 95.3% (363/381) | 75.0% (6/8) | 100.0% (8/8) | 66.3% |

### Overview 2: Multiple layers, final loop

Source: [multiple_layers_final_loop/evaluation.csv](multiple_layers_final_loop/evaluation.csv); balanced accuracy from [`test_all` in summary.json](multiple_layers_final_loop/summary.json).

| Concept | Present | Absent | Implicit | Similar | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Dog | 60.3% (47/78) | 93.4% (353/378) | 75.0% (6/8) | 37.5% (3/8) | 76.8% |
| Cat | 70.3% (52/74) | 96.3% (368/382) | 83.3% (5/6) | 62.5% (5/8) | 83.3% |
| Car | 87.5% (70/80) | 97.9% (368/376) | 100.0% (8/8) | 25.0% (1/4) | 92.7% |
| Tree | 73.7% (115/156) | 92.3% (277/300) | 100.0% (8/8) | 50.0% (4/8) | 83.0% |
| Chair | 73.9% (68/92) | 92.6% (337/364) | 75.0% (6/8) | N/A (0 eligible) | 83.2% |
| Butterfly | 72.0% (54/75) | 94.2% (359/381) | 87.5% (7/8) | 75.0% (6/8) | 83.1% |

### Overview 3: Final layer, multiple loops

Source: [final_layer_multiple_loops/evaluation.csv](final_layer_multiple_loops/evaluation.csv); balanced accuracy from [`test_all` in summary.json](final_layer_multiple_loops/summary.json).

| Concept | Present | Absent | Implicit | Similar | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Dog | 53.8% (42/78) | 88.6% (335/378) | 75.0% (6/8) | 25.0% (2/8) | 71.2% |
| Cat | 14.9% (11/74) | 93.7% (358/382) | 0.0% (0/6) | 87.5% (7/8) | 54.3% |
| Car | 82.5% (66/80) | 90.7% (341/376) | 100.0% (8/8) | 0.0% (0/4) | 86.6% |
| Tree | 67.9% (106/156) | 90.3% (271/300) | 100.0% (8/8) | 25.0% (2/8) | 79.1% |
| Chair | 57.6% (53/92) | 85.2% (310/364) | 100.0% (8/8) | N/A (0 eligible) | 71.4% |
| Butterfly | 44.0% (33/75) | 89.0% (339/381) | 100.0% (8/8) | 62.5% (5/8) | 66.5% |

### Overview 4: Multiple layers, multiple loops

Source: [multiple_layers_multiple_loops/evaluation.csv](multiple_layers_multiple_loops/evaluation.csv); balanced accuracy from [`test_all` in summary.json](multiple_layers_multiple_loops/summary.json).

| Concept | Present | Absent | Implicit | Similar | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Dog | 53.8% (42/78) | 96.6% (365/378) | 37.5% (3/8) | 87.5% (7/8) | 75.2% |
| Cat | 77.0% (57/74) | 96.1% (367/382) | 100.0% (6/6) | 25.0% (2/8) | 86.6% |
| Car | 90.0% (72/80) | 98.1% (369/376) | 100.0% (8/8) | 25.0% (1/4) | 94.1% |
| Tree | 74.4% (116/156) | 89.0% (267/300) | 100.0% (8/8) | 37.5% (3/8) | 81.7% |
| Chair | 87.0% (80/92) | 95.1% (346/364) | 100.0% (8/8) | N/A (0 eligible) | 91.0% |
| Butterfly | 76.0% (57/75) | 91.1% (347/381) | 100.0% (8/8) | 37.5% (3/8) | 83.5% |

## Analysis 1: Final layer, final loop

Condition key: `final_layer_final_loop`. Candidate features: **1,280**. Source: [final_layer_final_loop/summary.json](final_layer_final_loop/summary.json).

### 1.1 Training — `train`

Images used to fit activation thresholds, select predicates, and fit candidate rules. These are fitting-set results, not held-out performance.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 542 | 112 | 430 | 82.47% | 58.10% | 54.46% | 89.77% | 72.12% | 56.22% |
| Cat | 542 | 108 | 434 | 84.87% | 63.27% | 57.41% | 91.71% | 74.56% | 60.19% |
| Car | 542 | 108 | 434 | 95.39% | 88.07% | 88.89% | 97.00% | 92.95% | 88.48% |
| Tree | 542 | 210 | 332 | 87.08% | 86.08% | 79.52% | 91.87% | 85.70% | 82.67% |
| Chair | 542 | 121 | 421 | 82.10% | 63.04% | 47.93% | 91.92% | 69.93% | 54.46% |
| Butterfly | 542 | 108 | 434 | 83.95% | 65.67% | 40.74% | 94.70% | 67.72% | 50.29% |

### 1.2 Validation (validate) — `validation`

Combined familiar-prompt validation seeds and validation-only prompts. This set selects rule-tree depth; it is not an untouched final test.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 367 | 72 | 295 | 76.57% | 40.28% | 40.28% | 85.42% | 62.85% | 40.28% |
| Cat | 367 | 71 | 296 | 79.29% | 45.45% | 35.21% | 89.86% | 62.54% | 39.68% |
| Car | 367 | 69 | 298 | 89.92% | 74.24% | 71.01% | 94.30% | 82.65% | 72.59% |
| Tree | 367 | 132 | 235 | 86.65% | 86.73% | 74.24% | 93.62% | 83.93% | 80.00% |
| Chair | 367 | 77 | 290 | 80.65% | 54.84% | 44.16% | 90.34% | 67.25% | 48.92% |
| Butterfly | 367 | 67 | 300 | 81.20% | 47.62% | 29.85% | 92.67% | 61.26% | 36.70% |

### 1.3 Familiar-prompt test — `test`

Held-out seeds from regular prompts. Excludes all test-only prompt records.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 270 | 54 | 216 | 81.11% | 52.73% | 53.70% | 87.96% | 70.83% | 53.21% |
| Cat | 270 | 52 | 218 | 80.00% | 47.62% | 38.46% | 89.91% | 64.18% | 42.55% |
| Car | 270 | 56 | 214 | 88.52% | 74.51% | 67.86% | 93.93% | 80.89% | 71.03% |
| Tree | 270 | 104 | 166 | 86.30% | 83.84% | 79.81% | 90.36% | 85.08% | 81.77% |
| Chair | 270 | 60 | 210 | 78.15% | 51.06% | 40.00% | 89.05% | 64.52% | 44.86% |
| Butterfly | 270 | 51 | 219 | 81.48% | 51.61% | 31.37% | 93.15% | 62.26% | 39.02% |

### 1.4 Unseen-prompt test — `test_unseen_prompts`

All reviewed test-only images, across all concepts and explicit/implicit/similar groups. Each concept is evaluated on this full set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 186 | 24 | 162 | 73.66% | 23.40% | 45.83% | 77.78% | 61.81% | 30.99% |
| Cat | 186 | 22 | 164 | 82.80% | 18.75% | 13.64% | 92.07% | 52.85% | 15.79% |
| Car | 186 | 24 | 162 | 89.78% | 57.14% | 83.33% | 90.74% | 87.04% | 67.80% |
| Tree | 186 | 52 | 134 | 75.27% | 58.33% | 40.38% | 88.81% | 64.60% | 47.73% |
| Chair | 186 | 32 | 154 | 80.65% | 45.00% | 56.25% | 85.71% | 70.98% | 50.00% |
| Butterfly | 186 | 24 | 162 | 91.94% | 80.00% | 50.00% | 98.15% | 74.07% | 61.54% |

### 1.5 All test images — `test_all`

Union of familiar-prompt test and unseen-prompt test, counting each image once per concept. This is the population used for overview present/absent/balanced accuracy.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 456 | 78 | 378 | 78.07% | 39.22% | 51.28% | 83.60% | 67.44% | 44.44% |
| Cat | 456 | 74 | 382 | 81.14% | 39.66% | 31.08% | 90.84% | 60.96% | 34.85% |
| Car | 456 | 80 | 376 | 89.04% | 67.44% | 72.50% | 92.55% | 82.53% | 69.88% |
| Tree | 456 | 156 | 300 | 81.80% | 77.04% | 66.67% | 89.67% | 78.17% | 71.48% |
| Chair | 456 | 92 | 364 | 79.17% | 48.28% | 45.65% | 87.64% | 66.64% | 46.93% |
| Butterfly | 456 | 75 | 381 | 85.75% | 60.87% | 37.33% | 95.28% | 66.30% | 46.28% |

### 1.6 Explicit test prompts — `test_explicit`

Only explicit test-only prompts assigned to the concept in that row. Rows therefore use different images; this is not the full unseen-prompt set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 16 | 16 | 0 | 37.50% | 100.00% | 37.50% | N/A | N/A | 54.55% |
| Cat | 16 | 16 | 0 | 18.75% | 100.00% | 18.75% | N/A | N/A | 31.58% |
| Car | 16 | 16 | 0 | 81.25% | 100.00% | 81.25% | N/A | N/A | 89.66% |
| Tree | 16 | 16 | 0 | 75.00% | 100.00% | 75.00% | N/A | N/A | 85.71% |
| Chair | 16 | 16 | 0 | 31.25% | 100.00% | 31.25% | N/A | N/A | 47.62% |
| Butterfly | 16 | 16 | 0 | 37.50% | 100.00% | 37.50% | N/A | N/A | 54.55% |

### 1.7 Implicit test prompts — `test_implicit`

Only the implicit test-only prompt assigned to the concept in that row. Uses actual image labels, not intended prompt labels.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 8 | 8 | 0 | 62.50% | 100.00% | 62.50% | N/A | N/A | 76.92% |
| Cat | 6 | 6 | 0 | 0.00% | 0.00% | 0.00% | N/A | N/A | 0.00% |
| Car | 8 | 8 | 0 | 87.50% | 100.00% | 87.50% | N/A | N/A | 93.33% |
| Tree | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Chair | 8 | 8 | 0 | 75.00% | 100.00% | 75.00% | N/A | N/A | 85.71% |
| Butterfly | 8 | 8 | 0 | 75.00% | 100.00% | 75.00% | N/A | N/A | 85.71% |

### 1.8 Similar-concept test prompts — `test_similar`

Only the similar-concept test-only prompt assigned to the concept in that row. Uses actual labels; chair images in this group are all positive.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 8 | 0 | 8 | 0.00% | 0.00% | N/A | 0.00% | N/A | 0.00% |
| Cat | 8 | 0 | 8 | 75.00% | 0.00% | N/A | 75.00% | N/A | 0.00% |
| Car | 4 | 0 | 4 | 0.00% | 0.00% | N/A | 0.00% | N/A | 0.00% |
| Tree | 8 | 0 | 8 | 75.00% | 0.00% | N/A | 75.00% | N/A | 0.00% |
| Chair | 8 | 8 | 0 | 87.50% | 100.00% | 87.50% | N/A | N/A | 93.33% |
| Butterfly | 8 | 0 | 8 | 100.00% | 0.00% | N/A | 100.00% | N/A | 0.00% |

### 1.9 Familiar-prompt validation — `validation_familiar_prompts`

Validation seeds from regular prompts; a subset of the combined validation set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 271 | 56 | 215 | 78.23% | 47.06% | 42.86% | 87.44% | 65.15% | 44.86% |
| Cat | 271 | 55 | 216 | 78.97% | 47.62% | 36.36% | 89.81% | 63.09% | 41.24% |
| Car | 271 | 53 | 218 | 92.62% | 85.11% | 75.47% | 96.79% | 86.13% | 80.00% |
| Tree | 271 | 101 | 170 | 88.19% | 87.91% | 79.21% | 93.53% | 86.37% | 83.33% |
| Chair | 271 | 61 | 210 | 78.97% | 54.17% | 42.62% | 89.52% | 66.07% | 47.71% |
| Butterfly | 271 | 51 | 220 | 82.29% | 54.29% | 37.25% | 92.73% | 64.99% | 44.19% |

### 1.10 Unseen-prompt validation — `validation_unseen_prompts`

Images from validation-only prompts, across all concepts; a subset of the combined validation set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 96 | 16 | 80 | 71.88% | 23.81% | 31.25% | 80.00% | 55.63% | 27.03% |
| Cat | 96 | 16 | 80 | 80.21% | 38.46% | 31.25% | 90.00% | 60.63% | 34.48% |
| Car | 96 | 16 | 80 | 82.29% | 47.37% | 56.25% | 87.50% | 71.88% | 51.43% |
| Tree | 96 | 31 | 65 | 82.29% | 81.82% | 58.06% | 93.85% | 75.96% | 67.92% |
| Chair | 96 | 16 | 80 | 85.42% | 57.14% | 50.00% | 92.50% | 71.25% | 53.33% |
| Butterfly | 96 | 16 | 80 | 78.13% | 14.29% | 6.25% | 92.50% | 49.38% | 8.70% |

[Back to navigation](#navigation)

## Analysis 2: Multiple layers, final loop

Condition key: `all_layers_final_loop`. Candidate features: **14,080**. Source: [multiple_layers_final_loop/summary.json](multiple_layers_final_loop/summary.json).

### 2.1 Training — `train`

Images used to fit activation thresholds, select predicates, and fit candidate rules. These are fitting-set results, not held-out performance.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 542 | 112 | 430 | 92.99% | 84.91% | 80.36% | 96.28% | 88.32% | 82.57% |
| Cat | 542 | 108 | 434 | 95.76% | 96.70% | 81.48% | 99.31% | 90.40% | 88.44% |
| Car | 542 | 108 | 434 | 97.23% | 94.29% | 91.67% | 98.62% | 95.14% | 92.96% |
| Tree | 542 | 210 | 332 | 91.88% | 93.68% | 84.76% | 96.39% | 90.57% | 89.00% |
| Chair | 542 | 121 | 421 | 95.39% | 88.10% | 91.74% | 96.44% | 94.09% | 89.88% |
| Butterfly | 542 | 108 | 434 | 90.96% | 79.80% | 73.15% | 95.39% | 84.27% | 76.33% |

### 2.2 Validation (validate) — `validation`

Combined familiar-prompt validation seeds and validation-only prompts. This set selects rule-tree depth; it is not an untouched final test.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 367 | 72 | 295 | 86.65% | 67.16% | 62.50% | 92.54% | 77.52% | 64.75% |
| Cat | 367 | 71 | 296 | 89.92% | 75.76% | 70.42% | 94.59% | 82.51% | 72.99% |
| Car | 367 | 69 | 298 | 96.19% | 93.65% | 85.51% | 98.66% | 92.08% | 89.39% |
| Tree | 367 | 132 | 235 | 88.01% | 87.93% | 77.27% | 94.04% | 85.66% | 82.26% |
| Chair | 367 | 77 | 290 | 89.37% | 73.75% | 76.62% | 92.76% | 84.69% | 75.16% |
| Butterfly | 367 | 67 | 300 | 90.46% | 74.24% | 73.13% | 94.33% | 83.73% | 73.68% |

### 2.3 Familiar-prompt test — `test`

Held-out seeds from regular prompts. Excludes all test-only prompt records.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 270 | 54 | 216 | 87.78% | 70.59% | 66.67% | 93.06% | 79.86% | 68.57% |
| Cat | 270 | 52 | 218 | 91.48% | 82.22% | 71.15% | 96.33% | 83.74% | 76.29% |
| Car | 270 | 56 | 214 | 94.81% | 92.00% | 82.14% | 98.13% | 90.14% | 86.79% |
| Tree | 270 | 104 | 166 | 90.00% | 88.89% | 84.62% | 93.37% | 88.99% | 86.70% |
| Chair | 270 | 60 | 210 | 90.74% | 79.66% | 78.33% | 94.29% | 86.31% | 78.99% |
| Butterfly | 270 | 51 | 219 | 89.26% | 72.92% | 68.63% | 94.06% | 81.35% | 70.71% |

### 2.4 Unseen-prompt test — `test_unseen_prompts`

All reviewed test-only images, across all concepts and explicit/implicit/similar groups. Each concept is evaluated on this full set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 186 | 24 | 162 | 87.63% | 52.38% | 45.83% | 93.83% | 69.83% | 48.89% |
| Cat | 186 | 22 | 164 | 93.01% | 71.43% | 68.18% | 96.34% | 82.26% | 69.77% |
| Car | 186 | 24 | 162 | 97.85% | 85.71% | 100.00% | 97.53% | 98.77% | 92.31% |
| Tree | 186 | 52 | 134 | 80.11% | 69.23% | 51.92% | 91.04% | 71.48% | 59.34% |
| Chair | 186 | 32 | 154 | 86.02% | 58.33% | 65.63% | 90.26% | 77.94% | 61.76% |
| Butterfly | 186 | 24 | 162 | 92.47% | 67.86% | 79.17% | 94.44% | 86.81% | 73.08% |

### 2.5 All test images — `test_all`

Union of familiar-prompt test and unseen-prompt test, counting each image once per concept. This is the population used for overview present/absent/balanced accuracy.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 456 | 78 | 378 | 87.72% | 65.28% | 60.26% | 93.39% | 76.82% | 62.67% |
| Cat | 456 | 74 | 382 | 92.11% | 78.79% | 70.27% | 96.34% | 83.30% | 74.29% |
| Car | 456 | 80 | 376 | 96.05% | 89.74% | 87.50% | 97.87% | 92.69% | 88.61% |
| Tree | 456 | 156 | 300 | 85.96% | 83.33% | 73.72% | 92.33% | 83.03% | 78.23% |
| Chair | 456 | 92 | 364 | 88.82% | 71.58% | 73.91% | 92.58% | 83.25% | 72.73% |
| Butterfly | 456 | 75 | 381 | 90.57% | 71.05% | 72.00% | 94.23% | 83.11% | 71.52% |

### 2.6 Explicit test prompts — `test_explicit`

Only explicit test-only prompts assigned to the concept in that row. Rows therefore use different images; this is not the full unseen-prompt set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 16 | 16 | 0 | 31.25% | 100.00% | 31.25% | N/A | N/A | 47.62% |
| Cat | 16 | 16 | 0 | 62.50% | 100.00% | 62.50% | N/A | N/A | 76.92% |
| Car | 16 | 16 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Tree | 16 | 16 | 0 | 93.75% | 100.00% | 93.75% | N/A | N/A | 96.77% |
| Chair | 16 | 16 | 0 | 56.25% | 100.00% | 56.25% | N/A | N/A | 72.00% |
| Butterfly | 16 | 16 | 0 | 75.00% | 100.00% | 75.00% | N/A | N/A | 85.71% |

### 2.7 Implicit test prompts — `test_implicit`

Only the implicit test-only prompt assigned to the concept in that row. Uses actual image labels, not intended prompt labels.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 8 | 8 | 0 | 75.00% | 100.00% | 75.00% | N/A | N/A | 85.71% |
| Cat | 6 | 6 | 0 | 83.33% | 100.00% | 83.33% | N/A | N/A | 90.91% |
| Car | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Tree | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Chair | 8 | 8 | 0 | 75.00% | 100.00% | 75.00% | N/A | N/A | 85.71% |
| Butterfly | 8 | 8 | 0 | 87.50% | 100.00% | 87.50% | N/A | N/A | 93.33% |

### 2.8 Similar-concept test prompts — `test_similar`

Only the similar-concept test-only prompt assigned to the concept in that row. Uses actual labels; chair images in this group are all positive.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 8 | 0 | 8 | 37.50% | 0.00% | N/A | 37.50% | N/A | 0.00% |
| Cat | 8 | 0 | 8 | 62.50% | 0.00% | N/A | 62.50% | N/A | 0.00% |
| Car | 4 | 0 | 4 | 25.00% | 0.00% | N/A | 25.00% | N/A | 0.00% |
| Tree | 8 | 0 | 8 | 50.00% | 0.00% | N/A | 50.00% | N/A | 0.00% |
| Chair | 8 | 8 | 0 | 75.00% | 100.00% | 75.00% | N/A | N/A | 85.71% |
| Butterfly | 8 | 0 | 8 | 75.00% | 0.00% | N/A | 75.00% | N/A | 0.00% |

### 2.9 Familiar-prompt validation — `validation_familiar_prompts`

Validation seeds from regular prompts; a subset of the combined validation set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 271 | 56 | 215 | 86.35% | 67.27% | 66.07% | 91.63% | 78.85% | 66.67% |
| Cat | 271 | 55 | 216 | 89.30% | 77.08% | 67.27% | 94.91% | 81.09% | 71.84% |
| Car | 271 | 53 | 218 | 96.68% | 94.00% | 88.68% | 98.62% | 93.65% | 91.26% |
| Tree | 271 | 101 | 170 | 88.19% | 86.32% | 81.19% | 92.35% | 86.77% | 83.67% |
| Chair | 271 | 61 | 210 | 89.67% | 77.97% | 75.41% | 93.81% | 84.61% | 76.67% |
| Butterfly | 271 | 51 | 220 | 91.14% | 76.47% | 76.47% | 94.55% | 85.51% | 76.47% |

### 2.10 Unseen-prompt validation — `validation_unseen_prompts`

Images from validation-only prompts, across all concepts; a subset of the combined validation set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 96 | 16 | 80 | 87.50% | 66.67% | 50.00% | 95.00% | 72.50% | 57.14% |
| Cat | 96 | 16 | 80 | 91.67% | 72.22% | 81.25% | 93.75% | 87.50% | 76.47% |
| Car | 96 | 16 | 80 | 94.79% | 92.31% | 75.00% | 98.75% | 86.88% | 82.76% |
| Tree | 96 | 31 | 65 | 87.50% | 95.24% | 64.52% | 98.46% | 81.49% | 76.92% |
| Chair | 96 | 16 | 80 | 88.54% | 61.90% | 81.25% | 90.00% | 85.63% | 70.27% |
| Butterfly | 96 | 16 | 80 | 88.54% | 66.67% | 62.50% | 93.75% | 78.13% | 64.52% |

[Back to navigation](#navigation)

## Analysis 3: Final layer, multiple loops

Condition key: `final_layer_all_loops`. Candidate features: **5,120**. Source: [final_layer_multiple_loops/summary.json](final_layer_multiple_loops/summary.json).

### 3.1 Training — `train`

Images used to fit activation thresholds, select predicates, and fit candidate rules. These are fitting-set results, not held-out performance.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 542 | 112 | 430 | 85.24% | 66.67% | 57.14% | 92.56% | 74.85% | 61.54% |
| Cat | 542 | 108 | 434 | 88.01% | 83.08% | 50.00% | 97.47% | 73.73% | 62.43% |
| Car | 542 | 108 | 434 | 93.36% | 80.51% | 87.96% | 94.70% | 91.33% | 84.07% |
| Tree | 542 | 210 | 332 | 88.19% | 87.63% | 80.95% | 92.77% | 86.86% | 84.16% |
| Chair | 542 | 121 | 421 | 83.21% | 63.89% | 57.02% | 90.74% | 73.88% | 60.26% |
| Butterfly | 542 | 108 | 434 | 88.56% | 73.00% | 67.59% | 93.78% | 80.69% | 70.19% |

### 3.2 Validation (validate) — `validation`

Combined familiar-prompt validation seeds and validation-only prompts. This set selects rule-tree depth; it is not an untouched final test.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 367 | 72 | 295 | 76.57% | 39.71% | 37.50% | 86.10% | 61.80% | 38.57% |
| Cat | 367 | 71 | 296 | 80.65% | 50.00% | 18.31% | 95.61% | 56.96% | 26.80% |
| Car | 367 | 69 | 298 | 87.19% | 63.41% | 75.36% | 89.93% | 82.65% | 68.87% |
| Tree | 367 | 132 | 235 | 87.47% | 88.39% | 75.00% | 94.47% | 84.73% | 81.15% |
| Chair | 367 | 77 | 290 | 79.56% | 51.72% | 38.96% | 90.34% | 64.65% | 44.44% |
| Butterfly | 367 | 67 | 300 | 84.47% | 59.26% | 47.76% | 92.67% | 70.21% | 52.89% |

### 3.3 Familiar-prompt test — `test`

Held-out seeds from regular prompts. Excludes all test-only prompt records.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 270 | 54 | 216 | 81.11% | 52.94% | 50.00% | 88.89% | 69.44% | 51.43% |
| Cat | 270 | 52 | 218 | 79.26% | 42.31% | 21.15% | 93.12% | 57.14% | 28.21% |
| Car | 270 | 56 | 214 | 89.26% | 71.43% | 80.36% | 91.59% | 85.97% | 75.63% |
| Tree | 270 | 104 | 166 | 86.30% | 83.84% | 79.81% | 90.36% | 85.08% | 81.77% |
| Chair | 270 | 60 | 210 | 80.00% | 55.56% | 50.00% | 88.57% | 69.29% | 52.63% |
| Butterfly | 270 | 51 | 219 | 81.11% | 50.00% | 45.10% | 89.50% | 67.30% | 47.42% |

### 3.4 Unseen-prompt test — `test_unseen_prompts`

All reviewed test-only images, across all concepts and explicit/implicit/similar groups. Each concept is evaluated on this full set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 186 | 24 | 162 | 84.95% | 44.12% | 62.50% | 88.27% | 75.39% | 51.72% |
| Cat | 186 | 22 | 164 | 83.33% | 0.00% | 0.00% | 94.51% | 47.26% | 0.00% |
| Car | 186 | 24 | 162 | 89.25% | 55.26% | 87.50% | 89.51% | 88.50% | 67.74% |
| Tree | 186 | 52 | 134 | 77.42% | 63.89% | 44.23% | 90.30% | 67.26% | 52.27% |
| Chair | 186 | 32 | 154 | 79.03% | 43.40% | 71.88% | 80.52% | 76.20% | 54.12% |
| Butterfly | 186 | 24 | 162 | 82.26% | 34.48% | 41.67% | 88.27% | 64.97% | 37.74% |

### 3.5 All test images — `test_all`

Union of familiar-prompt test and unseen-prompt test, counting each image once per concept. This is the population used for overview present/absent/balanced accuracy.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 456 | 78 | 378 | 82.68% | 49.41% | 53.85% | 88.62% | 71.24% | 51.53% |
| Cat | 456 | 74 | 382 | 80.92% | 31.43% | 14.86% | 93.72% | 54.29% | 20.18% |
| Car | 456 | 80 | 376 | 89.25% | 65.35% | 82.50% | 90.69% | 86.60% | 72.93% |
| Tree | 456 | 156 | 300 | 82.68% | 78.52% | 67.95% | 90.33% | 79.14% | 72.85% |
| Chair | 456 | 92 | 364 | 79.61% | 49.53% | 57.61% | 85.16% | 71.39% | 53.27% |
| Butterfly | 456 | 75 | 381 | 81.58% | 44.00% | 44.00% | 88.98% | 66.49% | 44.00% |

### 3.6 Explicit test prompts — `test_explicit`

Only explicit test-only prompts assigned to the concept in that row. Rows therefore use different images; this is not the full unseen-prompt set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 16 | 16 | 0 | 56.25% | 100.00% | 56.25% | N/A | N/A | 72.00% |
| Cat | 16 | 16 | 0 | 0.00% | 0.00% | 0.00% | N/A | N/A | 0.00% |
| Car | 16 | 16 | 0 | 81.25% | 100.00% | 81.25% | N/A | N/A | 89.66% |
| Tree | 16 | 16 | 0 | 43.75% | 100.00% | 43.75% | N/A | N/A | 60.87% |
| Chair | 16 | 16 | 0 | 50.00% | 100.00% | 50.00% | N/A | N/A | 66.67% |
| Butterfly | 16 | 16 | 0 | 12.50% | 100.00% | 12.50% | N/A | N/A | 22.22% |

### 3.7 Implicit test prompts — `test_implicit`

Only the implicit test-only prompt assigned to the concept in that row. Uses actual image labels, not intended prompt labels.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 8 | 8 | 0 | 75.00% | 100.00% | 75.00% | N/A | N/A | 85.71% |
| Cat | 6 | 6 | 0 | 0.00% | 0.00% | 0.00% | N/A | N/A | 0.00% |
| Car | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Tree | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Chair | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Butterfly | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |

### 3.8 Similar-concept test prompts — `test_similar`

Only the similar-concept test-only prompt assigned to the concept in that row. Uses actual labels; chair images in this group are all positive.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 8 | 0 | 8 | 25.00% | 0.00% | N/A | 25.00% | N/A | 0.00% |
| Cat | 8 | 0 | 8 | 87.50% | 0.00% | N/A | 87.50% | N/A | 0.00% |
| Car | 4 | 0 | 4 | 0.00% | 0.00% | N/A | 0.00% | N/A | 0.00% |
| Tree | 8 | 0 | 8 | 25.00% | 0.00% | N/A | 25.00% | N/A | 0.00% |
| Chair | 8 | 8 | 0 | 87.50% | 100.00% | 87.50% | N/A | N/A | 93.33% |
| Butterfly | 8 | 0 | 8 | 62.50% | 0.00% | N/A | 62.50% | N/A | 0.00% |

### 3.9 Familiar-prompt validation — `validation_familiar_prompts`

Validation seeds from regular prompts; a subset of the combined validation set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 271 | 56 | 215 | 76.75% | 42.86% | 37.50% | 86.98% | 62.24% | 40.00% |
| Cat | 271 | 55 | 216 | 80.07% | 52.00% | 23.64% | 94.44% | 59.04% | 32.50% |
| Car | 271 | 53 | 218 | 89.67% | 71.19% | 79.25% | 92.20% | 85.72% | 75.00% |
| Tree | 271 | 101 | 170 | 88.93% | 89.01% | 80.20% | 94.12% | 87.16% | 84.38% |
| Chair | 271 | 61 | 210 | 80.81% | 59.18% | 47.54% | 90.48% | 69.01% | 52.73% |
| Butterfly | 271 | 51 | 220 | 84.87% | 59.26% | 62.75% | 90.00% | 76.37% | 60.95% |

### 3.10 Unseen-prompt validation — `validation_unseen_prompts`

Images from validation-only prompts, across all concepts; a subset of the combined validation set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 96 | 16 | 80 | 76.04% | 31.58% | 37.50% | 83.75% | 60.63% | 34.29% |
| Cat | 96 | 16 | 80 | 82.29% | 0.00% | 0.00% | 98.75% | 49.38% | 0.00% |
| Car | 96 | 16 | 80 | 80.21% | 43.48% | 62.50% | 83.75% | 73.13% | 51.28% |
| Tree | 96 | 31 | 65 | 83.33% | 85.71% | 58.06% | 95.38% | 76.72% | 69.23% |
| Chair | 96 | 16 | 80 | 76.04% | 11.11% | 6.25% | 90.00% | 48.13% | 8.00% |
| Butterfly | 96 | 16 | 80 | 83.33% | 0.00% | 0.00% | 100.00% | 50.00% | 0.00% |

[Back to navigation](#navigation)

## Analysis 4: Multiple layers, multiple loops

Condition key: `all_layers_all_loops`. Candidate features: **56,320**. Source: [multiple_layers_multiple_loops/summary.json](multiple_layers_multiple_loops/summary.json).

### 4.1 Training — `train`

Images used to fit activation thresholds, select predicates, and fit candidate rules. These are fitting-set results, not held-out performance.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 542 | 112 | 430 | 94.28% | 95.51% | 75.89% | 99.07% | 87.48% | 84.58% |
| Cat | 542 | 108 | 434 | 97.60% | 95.24% | 92.59% | 98.85% | 95.72% | 93.90% |
| Car | 542 | 108 | 434 | 98.34% | 93.81% | 98.15% | 98.39% | 98.27% | 95.93% |
| Tree | 542 | 210 | 332 | 92.80% | 91.30% | 90.00% | 94.58% | 92.29% | 90.65% |
| Chair | 542 | 121 | 421 | 95.94% | 89.60% | 92.56% | 96.91% | 94.74% | 91.06% |
| Butterfly | 542 | 108 | 434 | 96.68% | 93.27% | 89.81% | 98.39% | 94.10% | 91.51% |

### 4.2 Validation (validate) — `validation`

Combined familiar-prompt validation seeds and validation-only prompts. This set selects rule-tree depth; it is not an untouched final test.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 367 | 72 | 295 | 89.92% | 81.82% | 62.50% | 96.61% | 79.56% | 70.87% |
| Cat | 367 | 71 | 296 | 95.37% | 92.19% | 83.10% | 98.31% | 90.70% | 87.41% |
| Car | 367 | 69 | 298 | 97.55% | 94.12% | 92.75% | 98.66% | 95.71% | 93.43% |
| Tree | 367 | 132 | 235 | 88.28% | 86.78% | 79.55% | 93.19% | 86.37% | 83.00% |
| Chair | 367 | 77 | 290 | 91.28% | 74.19% | 89.61% | 91.72% | 90.67% | 81.18% |
| Butterfly | 367 | 67 | 300 | 91.55% | 80.00% | 71.64% | 96.00% | 83.82% | 75.59% |

### 4.3 Familiar-prompt test — `test`

Held-out seeds from regular prompts. Excludes all test-only prompt records.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 270 | 54 | 216 | 89.63% | 78.26% | 66.67% | 95.37% | 81.02% | 72.00% |
| Cat | 270 | 52 | 218 | 93.70% | 85.71% | 80.77% | 96.79% | 88.78% | 83.17% |
| Car | 270 | 56 | 214 | 95.93% | 94.12% | 85.71% | 98.60% | 92.16% | 89.72% |
| Tree | 270 | 104 | 166 | 88.15% | 86.00% | 82.69% | 91.57% | 87.13% | 84.31% |
| Chair | 270 | 60 | 210 | 94.07% | 85.48% | 88.33% | 95.71% | 92.02% | 86.89% |
| Butterfly | 270 | 51 | 219 | 87.04% | 63.79% | 72.55% | 90.41% | 81.48% | 67.89% |

### 4.4 Unseen-prompt test — `test_unseen_prompts`

All reviewed test-only images, across all concepts and explicit/implicit/similar groups. Each concept is evaluated on this full set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 186 | 24 | 162 | 88.71% | 66.67% | 25.00% | 98.15% | 61.57% | 36.36% |
| Cat | 186 | 22 | 164 | 91.94% | 65.22% | 68.18% | 95.12% | 81.65% | 66.67% |
| Car | 186 | 24 | 162 | 97.85% | 85.71% | 100.00% | 97.53% | 98.77% | 92.31% |
| Tree | 186 | 52 | 134 | 77.96% | 61.22% | 57.69% | 85.82% | 71.76% | 59.41% |
| Chair | 186 | 32 | 154 | 92.47% | 75.00% | 84.38% | 94.16% | 89.27% | 79.41% |
| Butterfly | 186 | 24 | 162 | 90.86% | 60.61% | 83.33% | 91.98% | 87.65% | 70.18% |

### 4.5 All test images — `test_all`

Union of familiar-prompt test and unseen-prompt test, counting each image once per concept. This is the population used for overview present/absent/balanced accuracy.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 456 | 78 | 378 | 89.25% | 76.36% | 53.85% | 96.56% | 75.20% | 63.16% |
| Cat | 456 | 74 | 382 | 92.98% | 79.17% | 77.03% | 96.07% | 86.55% | 78.08% |
| Car | 456 | 80 | 376 | 96.71% | 91.14% | 90.00% | 98.14% | 94.07% | 90.57% |
| Tree | 456 | 156 | 300 | 83.99% | 77.85% | 74.36% | 89.00% | 81.68% | 76.07% |
| Chair | 456 | 92 | 364 | 93.42% | 81.63% | 86.96% | 95.05% | 91.01% | 84.21% |
| Butterfly | 456 | 75 | 381 | 88.60% | 62.64% | 76.00% | 91.08% | 83.54% | 68.67% |

### 4.6 Explicit test prompts — `test_explicit`

Only explicit test-only prompts assigned to the concept in that row. Rows therefore use different images; this is not the full unseen-prompt set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 16 | 16 | 0 | 18.75% | 100.00% | 18.75% | N/A | N/A | 31.58% |
| Cat | 16 | 16 | 0 | 56.25% | 100.00% | 56.25% | N/A | N/A | 72.00% |
| Car | 16 | 16 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Tree | 16 | 16 | 0 | 81.25% | 100.00% | 81.25% | N/A | N/A | 89.66% |
| Chair | 16 | 16 | 0 | 68.75% | 100.00% | 68.75% | N/A | N/A | 81.48% |
| Butterfly | 16 | 16 | 0 | 75.00% | 100.00% | 75.00% | N/A | N/A | 85.71% |

### 4.7 Implicit test prompts — `test_implicit`

Only the implicit test-only prompt assigned to the concept in that row. Uses actual image labels, not intended prompt labels.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 8 | 8 | 0 | 37.50% | 100.00% | 37.50% | N/A | N/A | 54.55% |
| Cat | 6 | 6 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Car | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Tree | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Chair | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Butterfly | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |

### 4.8 Similar-concept test prompts — `test_similar`

Only the similar-concept test-only prompt assigned to the concept in that row. Uses actual labels; chair images in this group are all positive.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 8 | 0 | 8 | 87.50% | 0.00% | N/A | 87.50% | N/A | 0.00% |
| Cat | 8 | 0 | 8 | 25.00% | 0.00% | N/A | 25.00% | N/A | 0.00% |
| Car | 4 | 0 | 4 | 25.00% | 0.00% | N/A | 25.00% | N/A | 0.00% |
| Tree | 8 | 0 | 8 | 37.50% | 0.00% | N/A | 37.50% | N/A | 0.00% |
| Chair | 8 | 8 | 0 | 100.00% | 100.00% | 100.00% | N/A | N/A | 100.00% |
| Butterfly | 8 | 0 | 8 | 37.50% | 0.00% | N/A | 37.50% | N/A | 0.00% |

### 4.9 Familiar-prompt validation — `validation_familiar_prompts`

Validation seeds from regular prompts; a subset of the combined validation set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 271 | 56 | 215 | 89.67% | 81.82% | 64.29% | 96.28% | 80.28% | 72.00% |
| Cat | 271 | 55 | 216 | 94.46% | 93.48% | 78.18% | 98.61% | 88.40% | 85.15% |
| Car | 271 | 53 | 218 | 97.42% | 94.23% | 92.45% | 98.62% | 95.54% | 93.33% |
| Tree | 271 | 101 | 170 | 90.77% | 88.00% | 87.13% | 92.94% | 90.03% | 87.56% |
| Chair | 271 | 61 | 210 | 93.36% | 84.13% | 86.89% | 95.24% | 91.06% | 85.48% |
| Butterfly | 271 | 51 | 220 | 91.51% | 79.17% | 74.51% | 95.45% | 84.98% | 76.77% |

### 4.10 Unseen-prompt validation — `validation_unseen_prompts`

Images from validation-only prompts, across all concepts; a subset of the combined validation set.

| Concept | N | Positive | Negative | Accuracy | Precision | Recall | Specificity | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dog | 96 | 16 | 80 | 90.63% | 81.82% | 56.25% | 97.50% | 76.88% | 66.67% |
| Cat | 96 | 16 | 80 | 97.92% | 88.89% | 100.00% | 97.50% | 98.75% | 94.12% |
| Car | 96 | 16 | 80 | 97.92% | 93.75% | 93.75% | 98.75% | 96.25% | 93.75% |
| Tree | 96 | 31 | 65 | 81.25% | 80.95% | 54.84% | 93.85% | 74.34% | 65.38% |
| Chair | 96 | 16 | 80 | 85.42% | 53.33% | 100.00% | 82.50% | 91.25% | 69.57% |
| Butterfly | 96 | 16 | 80 | 91.67% | 83.33% | 62.50% | 97.50% | 80.00% | 71.43% |

[Back to navigation](#navigation)

## Provenance and scope

Raw observations, labels, and generation artifacts remain in the parent run folder. Rules and predictions are in each condition folder linked above. This report does not claim causal control or statistical significance. Diagnostic groups contain few images, and images sharing a prompt are correlated.

Comparison SHA-256: `43040f5b487af64809f2c25e5397fee31d23f2dc1b70a3e12085f17d37ea5315`.
