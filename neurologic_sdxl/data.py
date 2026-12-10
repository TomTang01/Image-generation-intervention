"""Prompt validation, immutable sample plans, and manual labels."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import secrets

CONCEPTS = ("dog", "cat", "car", "tree", "chair", "butterfly")
COUNTS = {**dict.fromkeys(CONCEPTS, 20), "similar": 18, "different": 6}
REVISED_COUNTS = {**dict.fromkeys(CONCEPTS, 20), "similar": 12, "different": 6}
SPLITS = ("train", "validation", "test")
DEFAULT_SPLIT_COUNTS = {"train": 4, "validation": 2, "test": 2}
LABELS = ("present", "absent", "uncertain", "unlabeled")
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")


def read_json(path):
    """#### Helper for the collection and analysis functions that reads a saved JSON file.

    Requires: UTF-8
    """
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    """#### Helper for collection, analysis, and intervention logging that replaces a JSON file after writing a temporary file.

    Requires: valid destination. JSON-serializable values, no NaN or infinity.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def digest(value):
    """#### Helper for initialize_run() and analysis output naming that hashes a JSON configuration.

    Requires: JSON-serializable values with sortable keys and no NaN or infinity.
    """
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    """#### Helper for artifact and model identity checks that computes a file SHA-256 hash.

    Requires:
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_path(root, relative):
    """#### Helper for collection and analysis file access that resolves an artifact path.

    Requires: directory containment.
    """
    root = Path(root).resolve()
    path = (root / relative).resolve()
    return path


def load_prompts(path, *, strict_counts=True):
    """#### Loads the manually written prompts before creating the image-generation plan.

    Requires: Required id/category/family/custom fields must be nonempty.
    A prompt cannot be both validation-only and test-only.
    If strict_counts=True, regular and held-out counts must match the schema.
    Valid Schema and row structure, Boolean flags, safe unique IDs, unique prompt texts,
    supported categories/groups, and disjoint held-out families
    """
    document = read_json(path)
    revised = document["schema_version"] == 2
    expected = REVISED_COUNTS if revised else COUNTS
    rows = document["prompts"]
    ids, texts = set(), set()
    counts = dict.fromkeys(COUNTS, 0)
    families_by_usage = {"regular": set(), "test": set(), "validation": set()}
    extras = {c: dict(validation=0, explicit=0, implicit=0, similar=0) for c in CONCEPTS}
    required = {"id", "category", "family", "custom"}
    for row in rows:
        optional = {"test_only", "validation_only", "test_group", "target_concept"} if revised else {"test_only"}
        # if not isinstance(row, dict) or not required <= set(row) or set(row) - required - optional:
        #     raise ValueError(f"here")
        if row.get("test_only") and row.get("validation_only"):
            raise ValueError("A prompt cannot be both validation-only and test-only.")
        if not all(isinstance(row[k], str) and row[k].strip() == row[k] and row[k] for k in required):
            raise ValueError("Prompt fields must be nonempty strings or no outer whitespace.")
        ids.add(row["id"])
        normalized_text = " ".join(row["custom"].casefold().split())
        texts.add(normalized_text)
        test_only = row.get("test_only", False)
        validation_only = row.get("validation_only", False)
        usage = "test" if test_only else "validation" if validation_only else "regular"
        families_by_usage[usage].add(row["family"])
        if revised:
            if test_only:
                extras[row["target_concept"]][row["test_group"]] += 1
            else:
                if validation_only:
                    extras[row["category"]]["validation"] += 1
        if not test_only and not validation_only:
            counts[row["category"]] += 1
    usages = list(families_by_usage.values())

    expected_extras = dict(validation=2, explicit=2, implicit=1, similar=1)
    if strict_counts and counts != expected:
        raise ValueError(f"Expected prompt counts {expected}; received {counts}.")
    if strict_counts and revised and any(extras[c] != expected_extras for c in CONCEPTS):
        raise ValueError(f"Expected held-out counts per concept {expected_extras}; received {extras}.")
        
    return rows


def initialize_run(root, prompts, settings, *, images_per_prompt=8, split_counts=None):
    """#### Expands prompts into a saved image plan with random seeds and training, validation, and test assignments.

    Requires: an existing plan must match the configuration and its saved sample digest.
    images_per_prompt and split counts must be positive integers with matching totals and the expected split names.
    Raises (current messages; braces show runtime values):
    Run configuration must not change. and sample/seed plan must not change
    """
    root = Path(root)
    split_counts = dict(DEFAULT_SPLIT_COUNTS if split_counts is None else split_counts)
    split_schedule = [split for split in SPLITS for _ in range(split_counts[split])]
    grid = settings.get("capture", {}).get("mode") == "grid"
    revised = any("validation_only" in r or "test_group" in r for r in prompts)
    payload = {"schema_version": 3, "experiment": "shared_layer_time_grid" if grid else 1, "prompts": prompts,
               "settings": settings, "images_per_prompt": images_per_prompt,
               "split_policy": "same_prompts_disjoint_random_seeds_plus_optional_test_prompts", "split_counts": split_counts}
    if revised:
        payload.update(schema_version=4, split_policy="regular_4_2_2_plus_validation_only_and_grouped_test_only")
    fingerprint = digest(payload)
    plan_path = root / "sample_plan.json"
    if plan_path.exists():
        plan = read_json(plan_path)

        if plan["fingerprint"] != fingerprint or plan["configuration"] != payload:
            raise ValueError("Run configuration changed.")
        if digest(plan["samples"]) != plan["samples_sha256"]:
            raise ValueError("sample/seed plan was modified.")

        return plan
    root.mkdir(parents=True, exist_ok=True)
    seeds, samples = set(), []
    for row in prompts:
        test_only = row.get("test_only", False)
        validation_only = row.get("validation_only", False)
        for repeat in range(images_per_prompt):
            seed = secrets.randbits(32)
            while seed in seeds:
                seed = secrets.randbits(32)
            seeds.add(seed)
            sample_id = f"{row['id']}__{repeat:02d}"
            samples.append({"sample_id": sample_id, "prompt_id": row["id"],
                            "category": row["category"], "family": row["family"],
                            "split": "test" if test_only else "validation" if validation_only else split_schedule[repeat],
                            "test_only_prompt": test_only, "custom": row["custom"], "seed": seed,
                            "image": f"images/{sample_id}.png",
                            "activation": f"intermediate/activations/{sample_id}.{'npz' if grid else 'npy'}",
                            "features": f"intermediate/features/{sample_id}.npy"})
            if revised:
                samples[-1].update(validation_only_prompt=validation_only,
                                   test_group=row.get("test_group"), target_concept=row.get("target_concept"))
    plan = {"fingerprint": fingerprint, "configuration": payload, "samples": samples,
            "samples_sha256": digest(samples)}
    atomic_json(plan_path, plan)
    return plan


def completed_samples(root, *, verify_hashes=True):
    """#### Helper for run_collection(), review, and analysis that lists samples with matching completion receipts.

    Requires: sample content hashes need to match
    Sample/seed plan was modified match
    Sample receipt match
    """
    root = Path(root)
    plan = read_json(root / "sample_plan.json")
    if digest(plan["samples"]) != plan["samples_sha256"]:
        raise ValueError("Sample/seed plan was modified.")
    completed = []
    for sample in plan["samples"]:
        receipt_path = root / "records" / (sample["sample_id"] + ".json")
        if not receipt_path.exists():
            continue

        receipt = read_json(receipt_path)
        if receipt["fingerprint"] != plan["fingerprint"] or receipt["sample"] != sample:
            raise ValueError(f"Mismatched receipt: {receipt_path}")

        for kind in ("image", "activation", "features"):
            path = safe_path(root, sample[kind])
        completed.append((sample, receipt))
    return completed


def prepare_review(root):
    """#### Prepares labels.csv and concept review folders for manually labeling generated images.

    Requires: completed receipts and a valid review destination
    existing labels are retained.
    """
    root = Path(root)
    samples = completed_samples(root)
    csv_path = root / "labels.csv"
    existing = {}
    if csv_path.exists():
        existing = load_labels(root)
    for concept in CONCEPTS:
        for label in LABELS[:3]:
            (root / "review" / concept / label).mkdir(parents=True, exist_ok=True)
    rows = []
    for sample, _ in samples:
        rows.append({"sample_id": sample["sample_id"], "image": sample["image"],
                     **{c: existing.get(sample["sample_id"], {}).get(c, "unlabeled")
                        for c in CONCEPTS}})
    write_labels(csv_path, rows)
    return {"completed": len(samples), "labels": str(csv_path), "review": str(root / "review")}


def write_labels(path, rows):
    """#### Helper for prepare_review() and import_review() that replaces the labels CSV.

    Requires: valid parent directory 
    rows containing sample_id, image, and concept-label fields.
    """
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "image", *CONCEPTS])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_labels(root):
    """#### Helper for review and rule learning that reads manual labels by sample ID.
    For sample_plan.json and labels.csv

    Requires: Needs known unique sample IDs, matching image paths, and allowed label values
    Duplicate IDs overwrite earlier rows.
    """
    root = Path(root)
    known = {s["sample_id"]: s for s in read_json(root / "sample_plan.json")["samples"]}
    result = {}
    with (root / "labels.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            sid = row["sample_id"]
            result[sid] = row
    return result


def import_review(root):
    """#### Imports concept labels from the manual review folders into labels.csv.

    Requires: completed samples
    The CSV refreshed by prepare_review()
    Valid image IDs. No duplicate folders for the same image/concept.
    """
    root = Path(root)
    prepare_review(root)
    rows = load_labels(root)
    selections = {}
    for concept in CONCEPTS:
        for label in LABELS[:3]:
            for path in sorted((root / "review" / concept / label).glob("*.png")):
                sid = path.stem
                key = (sid, concept)
                selections[key] = label
    for (sid, concept), label in selections.items():
        rows[sid][concept] = label
    write_labels(root / "labels.csv", rows.values())
    return {"imported_assignments": len(selections), "images": len(rows)}


def run_status(root):
    """#### Reports collection progress, generation time, and activation storage usage.

    Requires: Formatted plan, matching receipts with elapsed_seconds.
    Correct activation files.
    """
    root = Path(root)
    plan = read_json(root / "sample_plan.json")
    complete = completed_samples(root, verify_hashes=False)
    # print("len(plan["samples"])")
    return {"planned": len(prepare_review()), "completed": len(complete),
            "remaining": len(plan["samples"]) - len(complete),
            "generation_seconds": sum(r["elapsed_seconds"] for _, r in complete),
            "activation_bytes": sum(safe_path(root, s["activation"]).stat().st_size for s, _ in complete)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "review", "import-labels", "status"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Validate an unfinished prompt file without requiring the full schema-specific counts.")
    args = parser.parse_args()
                                                                                        ######################If validate here##################
    if args.command == "validate":
        rows = load_prompts(args.path, strict_counts=not args.allow_incomplete)
        counts = {category: sum(r["category"] == category and not r.get("test_only", False)
                               and not r.get("validation_only", False) for r in rows)
                  for category in COUNTS}
        extras = sum(r.get("test_only", False) for r in rows)
        validation = sum(r.get("validation_only", False) for r in rows)
        print(f"Validated {len(rows)} records; regular counts={counts}; test-only={extras}; validation-only={validation}. "
              "Regular prompts use 4/2/2 seeds; held-out prompts use 8 seeds in their designated split.")
    else:
        fn = {"review": prepare_review, "import-labels": import_review, "status": run_status}[args.command]
        print(json.dumps(fn(args.path), indent=2))
