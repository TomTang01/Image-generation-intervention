"""Test method: NEUROLOGIC decision forest: one rule tree per layer/step, then vote.
"""
from __future__ import annotations

import csv
import importlib.metadata
from pathlib import Path
import time

import numpy as np
import argparse

from . import analysis
from .analysis import (CONDITIONS, RESULT_FOLDERS, diagnostic_indices, evaluation_rates,
                       explain_rules, fit_concept, load_analysis_inputs, load_framework, scores)
from .capture import CAPTURE_LOOPS, CAPTURE_SITES
from .data import CONCEPTS, atomic_json, digest, file_hash, read_json


def observation_groups(schema):
    """#### Helper for run_decision_forest() that groups features into the 16 layer/loop observation points.
    CAPTURE_SITES at steps 5, 15, 25, and 30

    Requires: Observation identities and complete coverage and groups must be valid
    """
    groups = {}
    for index, feature in enumerate(schema["features"]):
        module, call = feature["module"], feature["call"]
        key = f"{module}@{call}"
        groups.setdefault(key, {"id": key, "module": module, "call": call,
                                "final_call": call == 30, "source_feature_indices": []})
        groups[key]["source_feature_indices"].append(index)
    expected = [f"{module}@{call}" for call in CAPTURE_LOOPS for module in CAPTURE_SITES]
    return [groups[key] for key in expected]


def condition_groups(groups, condition):
    """#### Helper for run_decision_forest() that selects voters for each of the four layer/loop conditions.

    Requires: Observation groups with module/final_call fields and a condition from CONDITIONS.
    condition names must be valid
    """
    return [g for g in groups
            if (not condition.startswith("final_layer") or g["module"] == "conv_out:input")
            and (not condition.endswith("final_loop") or g["final_call"])]


def resolve_weights(tree_ids, overrides=None):
    """#### Helper for forest prediction and training that assigns each voter a supplied weight or default weight 1.

    Requires: Supplied weights must be finite, nonnegative
    Overrides should name known trees, and each voting condition needs at least one positive weight.
    """
    overrides = {} if overrides is None else overrides
    values = []
    for key in tree_ids:
        value = overrides.get(key, 1.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"Vote weight invalide for {key}: {value}")
        values.append(float(value))
    return values


def vote(votes, weights):
    """#### Combines local tree predictions by weighted majority, treating ties as absent.

    Requires: An [images,trees] binary vote matrix and one finite nonnegative weight per tree.
    Valid Shapes, binary votes, a positive total weight
    """
    votes = np.asarray(votes)
    weights = np.asarray(weights, dtype=float)
    scaled = weights / weights.max()
    fraction = (votes @ scaled) / scaled.sum()
    ties = np.isclose(fraction, .5, rtol=0, atol=1e-12)
    predicted = ((fraction > .5) & ~ties).astype(int)
    return predicted, fraction, ties


def predict_forest(X, model, *, framework=None, weight_overrides=None):
    """#### Applies saved local rules to collected features and combines their predictions by weighted voting.

    feature-column order must match
    Using predict_dnf()
    Feature shape/finiteness, saved tree structure, and override IDs must be valid
    individual weight values are explicitly checked by resolve_weights().
    """
    X = np.asarray(X)

    if framework is None:
        framework, _ = load_framework()
    trees = model["trees"]
    votes = np.column_stack([
        framework["predict_dnf"](X[:, tree["source_feature_indices"]],
                                 {int(k): v for k, v in tree["rules"].items()})
        for tree in trees])
    defaults = {tree["id"]: tree["weight"] for tree in trees}
    if weight_overrides is not None:
        resolve_weights(list(defaults), weight_overrides)
        defaults.update(weight_overrides)
    weights = resolve_weights(list(defaults), defaults)
    predicted, fraction, ties = vote(votes, weights)
    return {"prediction": predicted, "votes": votes,
            "positive_vote_fraction": fraction, "tie": ties}


def split_indices(completed, labels, concept):
    """#### Helper for run_decision_forest() that groups manually reviewed images into training, validation, and diagnostic test subsets.

    Requires: Completed sample metadata
    Present/absent labels for the selected concept
    """
    known = [i for i, (s, _) in enumerate(completed)
             if labels.get(s["sample_id"], {}).get(concept) in ("present", "absent")]
    subsets = {split: [i for i in known if completed[i][0]["split"] == split
                      and not completed[i][0].get("test_only_prompt", False)]
               for split in ("train", "validation", "test")}
    subsets["test_unseen_prompts"] = [i for i in known if completed[i][0]["split"] == "test"
                                       and completed[i][0].get("test_only_prompt", False)]
    subsets["test_all"] = sorted(subsets["test"] + subsets["test_unseen_prompts"])
    for group in ("explicit", "implicit", "similar"):
        subsets[f"test_{group}"] = diagnostic_indices(completed, labels, concept, group)
    for held_out, name in ((False, "validation_familiar_prompts"), (True, "validation_unseen_prompts")):
        subsets[name] = [i for i in subsets["validation"]
                         if bool(completed[i][0].get("validation_only_prompt")) == held_out]
    return subsets


def write_csv(path, fields, rows):
    """#### Helper for run_decision_forest() that exports prediction, voting, and evaluation tables.

    Requires: An existing parent directory with row keys matching the CSV field names.
    """
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def forest_run_name(config):
    """#### Helper for forest_destination() that names unweighted, layer-weighted, or custom forest runs.

    Requires:
    """
    weights = config.get("weights", {})
    if weights:
        layer_weights = []
        for site in CAPTURE_SITES:
            values = {mapping.get(f"{site}@{call}")
                      for mapping in weights.values() for call in CAPTURE_LOOPS}
            if None in values or len(values) != 1:
                return "custom-weights"
            layer_weights.append(values.pop())
        if len(set(layer_weights)) == 1:
            return "unweighted"
        return "layer-weights-" + "-".join(format(value, ".15g") for value in layer_weights)
    return "unweighted"


def forest_destination(root, config):
    """#### Helper for run_decision_forest() that separates forest results by weights and configuration.

    Requires: Serializable forest configuration.
    Configuration files exist.
    """
    destination = Path(root) / "analysis" / "decision_forest" / forest_run_name(config)
    saved = destination / "configuration.json"
    if saved.exists() and read_json(saved) != config:
        destination = destination.with_name(f"{destination.name}-{digest(config)[:16]}")               # Keep earlier results

    return destination


def run_decision_forest(root, *, weight_overrides=None, top_k=15, depths=(3, 5),
                        min_samples_leaf=3, allow_partial=False):
    """#### Trains 16 local trees per eligible concept and evaluates their votes under the four layer/loop conditions.

    Requires: Varified labels
    At least one concept must have both classes in regular train/validation/test splits.
    Positive predicate/depth/leaf settings, known override concepts/tree IDs, and positive weight totals.
    """
    root = Path(root).resolve()
    started = time.monotonic()
    print("Decision forest: verifying saved artifacts...", flush=True)
    plan, completed, labels, schema, X = load_analysis_inputs(root, allow_partial)
    groups = observation_groups(schema)
    overrides = {} if weight_overrides is None else weight_overrides
    weights = {c: dict(zip([g["id"] for g in groups],
                          resolve_weights([g["id"] for g in groups], overrides.get(c)))) for c in CONCEPTS}
    for c in CONCEPTS:
        for condition in CONDITIONS:
            ids = [g["id"] for g in condition_groups(groups, condition)]
            resolve_weights(ids, {key: weights[c][key] for key in ids})
    framework, framework_hash = load_framework()
    config = {"method": "decision_forest", "run_fingerprint": plan["fingerprint"],
              "labels_sha256": file_hash(root / "labels.csv"),
              "schema_sha256": file_hash(root / "feature_schema.json"),
              "framework_sha256": framework_hash, "implementation_sha256": file_hash(Path(__file__)),
              "shared_analysis_sha256": file_hash(Path(analysis.__file__)),
              "versions": {p: importlib.metadata.version(p) for p in ("numpy", "scikit-learn")},
              "top_k_per_class_per_tree": top_k, "depth_candidates": list(depths),
              "min_samples_leaf": min_samples_leaf, "allow_partial": allow_partial,
              "weights": weights, "vote_policy": "strict majority; ties absent; atol=1e-12",
              "weight_source": "equal" if not overrides else "user supplied (not inferred from neuron counts)",
              "sample_receipts": {s["sample_id"]: file_hash(root / "records" / (s["sample_id"] + ".json"))
                                  for s, _ in completed}}
    destination = forest_destination(root, config)
    if (destination / "comparison.json").exists():
        print(f"Using completed decision forest: {destination}", flush=True)
        return read_json(destination / "comparison.json")
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination / "configuration.json", config)
    atomic_json(destination / "sample_plan.json", plan)
    atomic_json(destination / "feature_schema.json", schema)
    atomic_json(destination / "tree_manifest.json", groups)
    (destination / "labels.csv").write_bytes((root / "labels.csv").read_bytes())
    reports = {condition: {} for condition in CONDITIONS}
    prediction_rows = {condition: [] for condition in CONDITIONS}
    skipped = {}
    for concept in CONCEPTS:
        subsets = split_indices(completed, labels, concept)
        y = np.array([int(labels.get(s["sample_id"], {}).get(concept) == "present") for s, _ in completed])
        if any(set(y[subsets[split]]) != {0, 1} for split in ("train", "validation", "test")):
            skipped[concept] = {"reason": "Each regular train/validation/test split needs both actual classes.",
                                "counts": {split: len(subsets[split]) for split in ("train", "validation", "test")}}
            continue
        train, validation = subsets["train"], subsets["validation"]
        trees, votes = [], []
        voter_reports = []

        for number, group in enumerate(groups, 1):
            print(f"Decision forest: {concept}, tree {number}/16 ({group['id']})", flush=True)
            columns = group["source_feature_indices"]
            local = X[:, columns]
            fitted = fit_concept(local[train], y[train], local[validation], y[validation],
                                 framework=framework, top_k=top_k, depths=depths,
                                 min_samples_leaf=min_samples_leaf)
            predicted = framework["predict_dnf"](local, fitted["rules"])
            votes.append(predicted)
            tree = {**group, **fitted, "weight": weights[concept][group["id"]]}
            trees.append(tree)
            names = [schema["features"][i] for i in columns]
            target = destination / "voters" / concept
            target.mkdir(parents=True, exist_ok=True)
            stem = f"tree_{number:02d}_loop_{group['call']:02d}_{group['module'].replace('.', '_').replace(':', '_')}"
            atomic_json(target / f"{stem}.json", {**tree, "features": names})
            (target / f"{stem}.txt").write_text(explain_rules(fitted["rules"], names), encoding="utf-8")
            voter_reports.append({"tree_id": group["id"], "selected_depth": fitted["selected_depth"],
                                  "retained_predicates": len(fitted["ordered_predicates"]),
                                  "splits": {split: scores(y[idx], predicted[idx]) for split, idx in subsets.items() if idx}})
        atomic_json(destination / "voters" / concept / "summary.json", voter_reports)
        all_votes = np.column_stack(votes)
        vote_rows = [{"sample_id": s["sample_id"], "split": s["split"], "label": labels.get(s["sample_id"], {}).get(concept, "unlabeled"),
                      **{g["id"]: int(all_votes[i, j]) for j, g in enumerate(groups)}} for i, (s, _) in enumerate(completed)]
        write_csv(destination / "voters" / concept / "votes.csv",
                  ["sample_id", "split", "label", *[g["id"] for g in groups]], vote_rows)

        for condition in CONDITIONS:
            ids = {g["id"] for g in condition_groups(groups, condition)}
            indices = [i for i, tree in enumerate(trees) if tree["id"] in ids]
            selected = [trees[i] for i in indices]
            selected_votes = all_votes[:, indices]
            predicted, fraction, ties = vote(selected_votes, [t["weight"] for t in selected])
            target = destination / RESULT_FOLDERS[condition]
            target.mkdir(exist_ok=True)
            model = {"concept": concept, "condition": condition, "source_feature_count": X.shape[1],
                     "source_schema_sha256": config["schema_sha256"], "vote_policy": config["vote_policy"],
                     "trees": selected}
            atomic_json(target / f"{concept}_forest.json", model)
            report = {"voters": len(selected), "weights": {t["id"]: t["weight"] for t in selected},
                      "total_retained_predicates": sum(len(t["ordered_predicates"]) for t in selected),
                      "total_clauses": sum(len(clauses) for t in selected for clauses in t["rules"].values()),
                      "splits": {}}
            for split, idx in subsets.items():
                if not idx:
                    continue
                report["splits"][split] = {**scores(y[idx], predicted[idx]),
                                           "families": len({completed[i][0]["family"] for i in idx}),
                                           "ties": int(ties[idx].sum())}
                for i in idx:
                    sample = completed[i][0]
                    prediction_rows[condition].append({"sample_id": sample["sample_id"], "concept": concept,
                        "split": split, "prompt_id": sample["prompt_id"], "test_group": sample.get("test_group"),
                        "target_concept": sample.get("target_concept"), "label": int(y[i]),
                        "prediction": int(predicted[i]), "positive_votes": int(selected_votes[i].sum()),
                        "voters": len(selected), "positive_vote_fraction": float(fraction[i]), "tie": bool(ties[i])})
            report["evaluation"] = evaluation_rates(report["splits"])
            reports[condition][concept] = report
    if not any(reports.values()):
        atomic_json(destination / "label_requirements.json", skipped)
        raise ValueError("No concepts have adequate reviewed label coverage.")
    result = {}

    for condition in CONDITIONS:
        target = destination / RESULT_FOLDERS[condition]
        summary = {"method": "decision_forest", "condition": condition,
                   "analysis_directory": str(target), "results": reports[condition],
                   "skipped_concepts": skipped, "vote_policy": config["vote_policy"],
                   "weight_source": config["weight_source"],
                   "limitations": "Votes are correlated; vote fractions are not calibrated probabilities. More trees increase the total rule budget. Test results do not select weights."}
        atomic_json(target / "summary.json", summary)
        write_csv(target / "predictions.csv", ["sample_id", "concept", "split", "prompt_id", "test_group",
                  "target_concept", "label", "prediction", "positive_votes", "voters", "positive_vote_fraction", "tie"],
                  prediction_rows[condition])
        write_csv(target / "evaluation.csv", ["concept", "group", "correct", "n", "accuracy",
                  "reviewed_group_images", "opposite_label_images"],
                  [{"concept": c, "group": group, **values} for c, report in reports[condition].items()
                   for group, values in report["evaluation"].items()])
        result[condition] = summary
    atomic_json(destination / "timing.json", {"total_wall_seconds": time.monotonic() - started})
    atomic_json(destination / "comparison.json", result)
    print(f"Decision forest complete: {destination}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--weights", type=Path, help="Optional JSON: concept -> module@call -> weight")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    run_decision_forest(args.run_dir, weight_overrides=read_json(args.weights) if args.weights else None,
                        allow_partial=args.allow_partial)
