"""rule learning after manual labeling. Reuses the classifier NEUROLOGIC framework."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import time
import importlib.metadata
import argparse

import numpy as np

from .data import (CONCEPTS, SPLITS, atomic_json, completed_samples, digest, file_hash,
                   load_labels, read_json, safe_path)

CONDITIONS = ("final_layer_final_loop", "all_layers_final_loop",
              "final_layer_all_loops", "all_layers_all_loops")
RESULT_FOLDERS = dict(zip(CONDITIONS, ("final_layer_final_loop", "multiple_layers_final_loop",
                                     "final_layer_multiple_loops", "multiple_layers_multiple_loops")))


def analysis_destination(root, condition, config):
    """#### Helper for analyze() that chooses a results directory while retaining earlier configurations.

    Requires: a nonempty existing analysis folder must contain configuration.json.
    """
    identity = digest(config)[:16]
    folder = Path(root) / "analysis" / RESULT_FOLDERS.get(condition, identity)
    saved = folder / "configuration.json"
    if saved.exists() and read_json(saved) != config:
        return folder / "revisions" / identity
    return folder


def select_features(schema, condition):
    """#### Helper for analyze() that selects the layer/loop features for one of the four tree conditions.

    Requires: A feature schema and a supported condition, or all; a named condition must select at
    least one feature. A valid analysis condition. Features for that condition is not empty
    """
    if condition == "all":
        return list(range(len(schema["features"])))
    selected = []
    for i, name in enumerate(schema["features"]):
        if condition.startswith("final_layer") and name["module"] != "conv_out:input":
            continue
        if condition.endswith("final_loop") and not name["final_call"]:
            continue
        selected.append(i)
    return selected


def load_framework(path=None):
    """#### Helper for tree and forest learning that loads the shared NEUROLOGIC notebook functions.

    Requires: 
    """
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "neurologic-image_classifiers" / "neurologic-framework.ipynb"
    document = read_json(path)
    namespace = {"__name__": "neurologic_shared_framework"}
    for i, cell in enumerate(document["cells"]):
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), f"{path.name}:cell{i}", "exec"), namespace)
    return namespace, file_hash(path)


def scores(y, predicted):
    """#### Helper for tree and forest evaluation that computes binary classification metrics.

    Requires: Aligned, nonempty one-dimensional arrays of binary labels and predictions
    """
    y, predicted = np.asarray(y), np.asarray(predicted)
    tp = int(((y == 1) & (predicted == 1)).sum())
    tn = int(((y == 0) & (predicted == 0)).sum())
    fp = int(((y == 0) & (predicted == 1)).sum())
    fn = int(((y == 1) & (predicted == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {"n": len(y), "positive": tp + fn, "negative": tn + fp,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": float((y == predicted).mean()), "precision": precision,
            "recall": recall, "specificity": specificity,
            "balanced_accuracy": (recall + specificity) / 2 if recall is not None and specificity is not None else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def diagnostic_indices(completed, labels, concept, group):
    """#### Helper for analyze() and split_indices() that selects reviewed explicit, implicit, or similar test examples.

    Requires: Full sample metadata and manual present/absent labels for the requested
    concept/group.
    """
    return [i for i, (sample, _) in enumerate(completed)
            if sample["split"] == "test" and sample.get("test_only_prompt", False)
            and sample.get("test_group") == group and sample.get("target_concept") == concept
            and labels.get(sample["sample_id"], {}).get(concept) in ("present", "absent")]


def evaluation_rates(splits):
    """#### Helper for tree and forest evaluation that summarizes present, absent, implicit, and similar accuracy.

    Requires:
    """
    def rate(metrics, positive):
        count = metrics.get("positive" if positive else "negative", 0)
        correct = metrics.get("tp" if positive else "tn", 0)
        return {"correct": correct, "n": count,
                "accuracy": correct / count if count else None,
                "reviewed_group_images": metrics.get("n", 0),
                "opposite_label_images": metrics.get("negative" if positive else "positive", 0)}

    return {"present": rate(splits["test_all"], True),
            "absent": rate(splits["test_all"], False),
            "implicit": rate(splits.get("test_implicit", {}), True),
            "similar": rate(splits.get("test_similar", {}), False)}


def fit_concept(X_train, y_train, X_validation, y_validation, *, framework, top_k=15,
                depths=(3, 5), min_samples_leaf=3):
    """#### Selects training predicates, fits candidate rule trees, and chooses the best tree on validation balanced accuracy.

    Requires: Training and validation each need reviewed present and absent examples
    """
    predicates, best_neuron = framework["extract_predicates_from_activations"](X_train, y_train, k=top_k)
    choices = []
    selected = None
    for depth in depths:
        rules, tree, ordered = framework["distil_to_dnfs_from_activations"](
            X_train, y_train, predicates, max_depth=depth,
            min_samples_leaf=min_samples_leaf, random_state=0, return_tree=True)
        predicted = framework["predict_dnf"](X_validation, rules)
        metrics = scores(y_validation, predicted)
        choices.append({"max_depth": depth, "node_count": int(tree.tree_.node_count), **metrics})
        rank = (metrics["balanced_accuracy"], -tree.tree_.node_count)           # Favor fewer nodes.
        if selected is None or rank > selected[0]:
            selected = (rank, rules, ordered, depth)
    return {"rules": selected[1], "ordered_predicates": selected[2],
            "selected_depth": selected[3], "predicates_by_class": predicates,
            "best_neuron": best_neuron, "validation_candidates": choices}


def explain_rules(rules, features):
    """#### Helper for tree and forest exports that writes readable present/absent AND/OR rules.

    Requires: Binary class rules with valid feature indices, thresholds, signs, and matching feature
    names
    """
    lines = []
    for label, clauses in sorted(rules.items()):
        lines.append("PRESENT" if int(label) == 1 else "ABSENT")                                ##############remove UNKNOWN here################
        if not clauses:
            lines.append("  FALSE")
        for clause in clauses:
            terms = []
            for feature, threshold, sign in clause:
                name = features[feature]
                terms.append(f"{name['module']}[call={name['call']}]."
                             f"{name['branch']}.{name['statistic']}.channel_{name['channel']} "
                             f"{'≥' if sign else '<'} {threshold:.8g}")
            lines.append("  OR (" + (" AND ".join(terms) or "TRUE") + ")")
    return "\n".join(lines)


#Verify
def load_analysis_inputs(root, allow_partial=False):
    """#### Loads collected features and manual labels before learning decision trees or forests.

    Requires: Completed analysis; a full collection unless allow_partial=True.
    """
    root = Path(root)
    plan = read_json(root / "sample_plan.json")
    completed = completed_samples(root)
    if not completed:
        raise ValueError("Generate and label images before analysis.")
    if not allow_partial and len(completed) != len(plan["samples"]):
        raise ValueError("Collection is incomplete do pilot diagnostics only.")
    labels = load_labels(root)
    schema = read_json(root / "feature_schema.json")
    names = schema["features"]
    matrix = np.stack([np.load(safe_path(root, s["features"]), allow_pickle=False) for s, _ in completed])
    if matrix.shape != (len(completed), len(names)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid feature matrix.")
    return plan, completed, labels, schema, matrix


def analyze(root, *, top_k=15, depths=(3, 5), min_samples_leaf=3, allow_partial=False,
            condition="all", _inputs=None):
    """#### Learns and evaluates concept rules for one combined layer/loop condition and saves its results.

    Requires: Valid analysis inputs and matching configuration when reusing saved results; concepts
    lacking both classes in each split are skipped. Predicate and tree settings must be positive, with at least one depth
    """
    root = Path(root)
    plan, completed, labels, source_schema, full_matrix = (
        load_analysis_inputs(root, allow_partial) if _inputs is None else _inputs)
    columns = select_features(source_schema, condition)
    names = [source_schema["features"][i] for i in columns]
    matrix = full_matrix[:, columns]
    schema = {**source_schema, "features": names, "condition": condition,
              "source_feature_indices": columns}
    framework, framework_hash = load_framework()
    config = {"run_fingerprint": plan["fingerprint"], "labels_sha256": file_hash(root / "labels.csv"),
              "framework_sha256": framework_hash, "analysis_sha256": file_hash(__file__),
              "versions": {p: importlib.metadata.version(p) for p in ("numpy", "scikit-learn")},
              "top_k_per_class": top_k, "depth_candidates": list(depths),
              "min_samples_leaf": min_samples_leaf, "allow_partial": allow_partial,
              "condition": condition, "source_feature_indices": columns,
              "schema_sha256": file_hash(root / "feature_schema.json"),
              "sample_receipts": {s["sample_id"]: file_hash(root / "records" / (s["sample_id"] + ".json"))
                                  for s, _ in completed}}

    def add_subset(name, indices):
        if indices:
        truth = np.array([int(labels[completed[i][0]["sample_id"]][concept] == "present") for i in indices])
        sets[name] = (indices, matrix[indices], truth)

    destination = analysis_destination(root, condition, config)
    if (destination / "summary.json").exists():
        return read_json(destination / "summary.json")
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination / "configuration.json", config)
    atomic_json(destination / "sample_plan.json", plan)
    atomic_json(destination / "feature_schema.json", schema)
    (destination / "labels.csv").write_bytes((root / "labels.csv").read_bytes())
    started = time.monotonic()
    reports, predictions, skipped = {}, [], {}
    for concept in CONCEPTS:
        sets = {}
        for split in SPLITS:
            indices = [i for i, (s, _) in enumerate(completed)
                       if s["split"] == split and not s.get("test_only_prompt", False)
                       and labels.get(s["sample_id"], {}).get(concept) in ("present", "absent")]
            y = np.array([int(labels[completed[i][0]["sample_id"]][concept] == "present") for i in indices])
            sets[split] = (indices, matrix[indices], y)
        if any(set(np.unique(values[2])) != {0, 1} for values in sets.values()):
            skipped[concept] = {"reason": "Every split needs reviewed present AND absent examples.",
                                "counts": {split: {"present": int((v[2] == 1).sum()),
                                                   "absent": int((v[2] == 0).sum())} for split, v in sets.items()}}
            continue
        fitted = fit_concept(sets["train"][1], sets["train"][2],
                             sets["validation"][1], sets["validation"][2], framework=framework,
                             top_k=top_k, depths=depths, min_samples_leaf=min_samples_leaf)
        report = {"selected_depth": fitted["selected_depth"],
                  "retained_predicates": len(fitted["ordered_predicates"]),
                  "clauses": sum(len(c) for c in fitted["rules"].values()), "splits": {}}
        unseen_indices = [i for i, (s, _) in enumerate(completed)
                          if s["split"] == "test" and s.get("test_only_prompt", False)
                          and labels.get(s["sample_id"], {}).get(concept) in ("present", "absent")]
        if unseen_indices:
            unseen_y = np.array([int(labels[completed[i][0]["sample_id"]][concept] == "present")
                                 for i in unseen_indices])
            sets["test_unseen_prompts"] = (unseen_indices, matrix[unseen_indices], unseen_y)
                
        add_subset("test_all", sorted(sets["test"][0] + unseen_indices))
        for group in ("explicit", "implicit", "similar"):
            add_subset(f"test_{group}", diagnostic_indices(completed, labels, concept, group))
        if any(s.get("validation_only_prompt") for s, _ in completed):
            for held_out, name in ((False, "validation_familiar_prompts"), (True, "validation_unseen_prompts")):
                add_subset(name, [i for i in sets["validation"][0]
                                  if bool(completed[i][0].get("validation_only_prompt")) == held_out])
        for split, (indices, X, y) in sets.items():
            predicted = framework["predict_dnf"](X, fitted["rules"])
            report["splits"][split] = {**scores(y, predicted),
                                      "families": len({completed[i][0]["family"] for i in indices})}
            for i, truth, prediction in zip(indices, y, predicted):
                sample = completed[i][0]
                predictions.append({"sample_id": sample["sample_id"], "concept": concept,
                                    "split": split, "family": sample["family"],
                                    "prompt_id": sample["prompt_id"],
                                    "test_group": sample.get("test_group"),
                                    "target_concept": sample.get("target_concept"),
                                    "label": int(truth), "prediction": int(prediction)})
        report["evaluation"] = evaluation_rates(report["splits"])
        atomic_json(destination / f"{concept}_rules.json", fitted)
        (destination / f"{concept}_rules.txt").write_text(explain_rules(fitted["rules"], names), encoding="utf-8")
        reports[concept] = report
    if not reports:
        atomic_json(destination / "label_requirements.json", skipped)
    with (destination / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "concept", "split", "family",
                                                   "prompt_id", "test_group", "target_concept", "label", "prediction"])
        writer.writeheader()
        writer.writerows(predictions)
    with (destination / "evaluation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["concept", "group", "correct", "n", "accuracy",
                                                   "reviewed_group_images", "opposite_label_images"])
        writer.writeheader()
        for concept, report in reports.items():
            for group, values in report["evaluation"].items():
                writer.writerow({"concept": concept, "group": group, **values})
    summary = {"analysis_directory": str(destination), "condition": condition,
               "candidate_features": len(columns), "results": reports, "skipped_concepts": skipped,
               "elapsed_seconds": time.monotonic() - started,
               "interpretation": "Output-label association using selected layer/call channel summaries; not causal control or model-logit fidelity.",
               "limitations": "The main test uses new seeds for familiar prompts. Optional test_unseen_prompts results are separate and exploratory; single-class subsets cannot estimate balanced accuracy. Report supports and family counts; images from the same prompt are correlated.",
               "cleanup_reminder": "Keep the shared cache until all four conditions and any spatial analyses are complete. Preserve permanent results before optional cache cleanup. No automatic deletion."}
    atomic_json(destination / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def analyze_conditions(root, **kwargs):
    """#### Runs all four combined-feature tree analyses and saves their comparison.

    Requires: Valid shared analysis inputs and analyze() options. Do not also pass condition or _inputs in kwargs.
    """
    root = Path(root)
    inputs = load_analysis_inputs(root, kwargs.get("allow_partial", False))
    results = {condition: analyze(root, condition=condition, _inputs=inputs, **kwargs)
               for condition in CONDITIONS}
    comparison = root / "analysis" / "comparison.json"
    if comparison.exists():
        previous = read_json(comparison)
        if previous != results:
            previous_id = digest(previous)[:16]
            atomic_json(root / "analysis" / "comparison_history" / f"{previous_id}.json", previous)
    atomic_json(comparison, results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--condition", choices=("all", *CONDITIONS), default="all")
    parser.add_argument("--all-conditions", action="store_true")
    args = parser.parse_args()
    if args.all_conditions:
        if args.condition != "all":
            parser.error("Use --all-conditions or --condition, not both.")
        analyze_conditions(args.run_dir, top_k=args.top_k, allow_partial=args.allow_partial)
    else:
        analyze(args.run_dir, top_k=args.top_k, allow_partial=args.allow_partial, condition=args.condition)
