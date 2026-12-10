## 1. The structure for the four folders `final_layer_final_loop`, `multiple_layers_final_loop`, `final_layer_multiple_loops`, `multiple_layers_multiple_loops` are identical:

| Files | What they contain |
|---|---|
| `dog_rules.json`, `cat_rules.json`, `car_rules.json`, `tree_rules.json`, `chair_rules.json`, `butterfly_rules.json` | Six saved rule models: present/absent rules, feature thresholds, selected predicates, selected tree depth, and validation results for candidate depths. |
| Corresponding six `*_rules.txt` files | txt versions of the rules, with feature descriptions instead of only numerical indices. |
| `feature_schema.json` | Explains each feature: layer, call, conditioning branch, channel, and mean/max statistic. Maps this condition’s feature indices back to the shared collection. Required to interpret the rules correctly. |
| `configuration.json` | Analysis settings and input identities: predicate budget, candidate depths, minimum leaf size, software versions, hashes, selected feature indices, and sample-receipt hashes. |
| `labels.csv` | identical to the `labels.csv` from the parent attempt2-grid-pilot folder. |
| `sample_plan.json` | identical to the `sample_plan.json` from the parent attempt2-grid-pilot folder. |
| `predictions.csv` | Actual label and predicted label for each evaluated image/concept/reporting group. An image can appear repeatedly because evaluation groups overlap. |
| `evaluation.csv` | Compact present, absent, implicit, and similar evaluation rates, including numerators and denominators. |
| `summary.json` | Detailed aggregate results per concept and split: accuracy, precision, recall, specificity, balanced accuracy, F1, confusion counts, rule size, and runtime. |


`feature_schema.json`:

Original +

- `condition`: analysis condition identifier.
- `source_feature_indices`: local-to-shared feature index mapping.


- `rules`: class `0` (absent) and `1` (present), each containing OR-connected clauses of AND-connected predicates.
- Rule predicate: `[feature_index, threshold, sign]`; `1` means `>=`, `0` means `<`. Indices refer to this condition's feature schema.
- `ordered_predicates`: unique `[feature_index, threshold]` pairs supplied to tree fitting; not all must appear in the final rules.
- `selected_depth`: validation-selected maximum tree depth.
- `predicates_by_class`: selected `[feature_index, threshold, support]` triples per class; support counts training images satisfying `feature >= threshold`.
- `best_neuron`: `[class, feature_index, threshold, purity, support]` for the highest-scoring training predicate; purity here is recall + specificity.
- `validation_candidates`: candidate `max_depth`, `node_count`, and validation metrics for each tested depth.

`<concept>_rules.txt` (e.g. `dog_rules.txt`):

- `ABSENT`, `PRESENT`: rules predicting each class.
- `OR (...)`: alternative clauses; any matching clause is sufficient for that class.
- `AND`: every predicate inside the clause must hold.
- Predicate text: layer, call, conditioning branch, mean/max statistic, channel, comparison, and threshold.
- `FALSE`: no clause predicts that class; `TRUE`: a clause with no conditions.

`configuration.json`:

- `run_fingerprint`: identity of the source collection configuration.
- `labels_sha256`: hash of the reviewed labels.
- `framework_sha256`: hash of the shared rule-learning notebook.
- `analysis_sha256`: hash of the analysis implementation.
- `versions`: NumPy and scikit-learn versions.
- `top_k_per_class`: maximum selected predicates per class, currently 15.
- `depth_candidates`: tested maximum tree depths, currently `[3, 5]`.
- `min_samples_leaf`: minimum training examples per leaf, currently 3.
- `allow_partial`: whether incomplete collections are allowed.
- `condition`: analysis condition identifier.
- `source_feature_indices`: local-to-shared feature index mapping.
- `schema_sha256`: hash of the shared collection's feature schema.
- `sample_receipts`: sample ID to completion-receipt hash mapping.

`predictions.csv` — one row per image, concept, and reporting split; overlapping splits repeat images:

- `sample_id`: image identifier.
- `concept`: concept being predicted.
- `split`: reporting subset, such as `train`, `test`, `test_all`, or `test_implicit`.
- `family`, `prompt_id`: source prompt family and identifier.
- `test_group`: `explicit`, `implicit`, `similar`, or blank.
- `target_concept`: intended diagnostic target, or blank.
- `label`: reviewed truth, `0` absent or `1` present.
- `prediction`: rule prediction, `0` absent or `1` present.

`evaluation.csv` — one row per concept and evaluation group:

- `concept`: evaluated concept.
- `group`: `present`/`absent` use all test images; `implicit` uses positive implicit-test images; `similar` uses negative similar-test images.
- `correct`: correct predictions among the qualifying images.
- `n`: qualifying image count; positives for present/implicit, negatives for absent/similar.
- `accuracy`: `correct / n`; recall for present/implicit, specificity for absent/similar; blank when `n = 0`.
- `reviewed_group_images`: all reviewed images in the source group before selecting positives or negatives.
- `opposite_label_images`: reviewed images with the opposite label, excluded from this rate's denominator.

`summary.json`:

- `analysis_directory`: location of this condition's results.
- `condition`: analysis condition identifier.
- `candidate_features`: number of available feature columns.
- `results`: reports keyed by concept, with the fields below.
- `results.<concept>.selected_depth`: selected maximum tree depth.
- `results.<concept>.retained_predicates`: unique predicates supplied to tree fitting.
- `results.<concept>.clauses`: total rule clauses across absent and present classes.
- `results.<concept>.splits`: metrics keyed by training, validation, test, and diagnostic subset.
- Split `n`, `positive`, `negative`: evaluated image count and actual-label counts.
- Split `tp`, `tn`, `fp`, `fn`: true-positive, true-negative, false-positive, and false-negative counts.
- Split `accuracy`: fraction of all predictions correct.
- Split `precision`: fraction of predicted positives actually positive.
- Split `recall`, `specificity`: fractions of actual positives/negatives correctly predicted.
- Split `balanced_accuracy`: mean of recall and specificity; null if either class is missing.
- Split `f1`: harmonic mean of precision and recall.
- Split `families`: number of distinct prompt families evaluated.
- `results.<concept>.evaluation`: the same four group rates and counts as `evaluation.csv`.
- `skipped_concepts`: concepts not analyzed, with reasons and label counts.
- `elapsed_seconds`: analysis runtime.
- `interpretation`: what the results measure.
- `limitations`: evaluation caveats.
- `cleanup_reminder`: shared-cache retention guidance.


## 2. The `decision_forest` folder stores all the results for the decision forest attempt.

```text
decision_forest/
|-- unweighted/                 # Equal-vote forest run
`-- layer-weights-46-27-10-7/    # Forest run using layer weights 46:27:10:7
```

Each run folder contains:

```text
<run>/
|-- comparison.json             # Four-condition forest comparison for this run
|-- configuration.json          # Training settings, vote weights, and input hashes
|-- feature_schema.json         # All 56,320 shared feature descriptions
|-- labels.csv                  # Reviewed label snapshot
|-- sample_plan.json            # Generation plan snapshot
|-- tree_manifest.json          # The 16 layer/call groups and shared feature indices
|-- timing.json                 # Total analysis wall time
|-- final_layer_final_loop/     # 1 voter per concept
|-- multiple_layers_final_loop/ # 4 voters per concept
|-- final_layer_multiple_loops/ # 4 voters per concept
|-- multiple_layers_multiple_loops/ # 16 voters per concept
`-- voters/
    |-- dog/
    |-- cat/
    |-- car/
    |-- tree/
    |-- chair/
    `-- butterfly/
```

Each of the four condition folders:

```text
<condition>/
|-- dog_forest.json
|-- cat_forest.json
|-- car_forest.json
|-- tree_forest.json
|-- chair_forest.json
|-- butterfly_forest.json
|-- predictions.csv
|-- evaluation.csv
`-- summary.json
```

- `<concept>_forest.json`: selected local trees, their rules, weights, feature mappings, and voting policy.
- `predictions.csv`: ensemble predictions, positive vote counts, voter counts, weighted positive vote fractions, and ties.
- `evaluation.csv`: present, absent, implicit, and similar rates, using the columns described above.
- `summary.json`: ensemble metrics per concept/split, voting details, and limitations.
- Voting: positive weight must exceed half the total; ties predict absent.

Each `voters/<concept>/` folder:

```text
voters/<concept>/
|-- tree_01_loop_05_mid_block.json
|-- tree_01_loop_05_mid_block.txt
|-- ...                        # One JSON/TXT pair per layer/call
|-- tree_16_loop_30_conv_out_input.json
|-- tree_16_loop_30_conv_out_input.txt
|-- votes.csv
`-- summary.json
```

- `tree_*.json`: one local tree's rules, selected predicates/depth, validation results, weight, and feature descriptions.
- `tree_*.txt`: readable absent/present rules for that local tree.
- `votes.csv`: image ID, reporting split, true label, and each of the 16 trees' binary votes.
- `summary.json`: individual-tree metrics by reporting split.
- Each concept has 16 local trees; the six concepts total 96 trees per run.

`layer-weights-46-27-10-7/`:

- Contains its own comparison, configuration, schema, labels, sample plan, manifest, timing, four condition folders, and `voters/`.
- Uses weights 46, 27, 10, and 7 for middle block, up-block-0 attention, up-block-1 attention, and final hidden input, respectively.
- The original equal-vote results are in the sibling `unweighted/` folder.
- `analysis/comparison.json` contains the combined-feature tree results; forest comparisons are stored separately inside each forest run.
