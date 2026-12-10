from __future__ import annotations

from contextlib import contextmanager
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import time
import torch

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .capture import (FinalHiddenCapture, MultiSiteCapture, CAPTURE_SITES, CAPTURE_LOOPS, feature_names)
from .data import (atomic_json, completed_samples, file_hash, initialize_run, load_prompts, read_json, run_status, safe_path)


def artifact_identity(path):
    """#### Helper for make_settings() that records model-file or model-directory hashes.

    Requires: The path should be of model files or a directory of model files.
    The path should exist.
    inventory.
    """
    path = Path(path).resolve()
    if path.is_file():
        return {"path": str(path), "sha256": file_hash(path), "bytes": path.stat().st_size}
    files = sorted(p for p in path.rglob("*") if p.is_file() and ".cache" not in p.parts)
    return {"path": str(path), "files": {p.relative_to(path).as_posix(): file_hash(p) for p in files}}


def make_settings(ns, source_hash):
    """#### Helper for run_collection() that records the generation and capture settings used by the image plan.
    Persist all generation/capture choices, for resume

    Requires: The notebook namespace must contain model paths and generation settings
    steps >= 1, dimensions divisible by 8, capture mode final or grid.
    Grid capture requires the intended 30-call schedule, positive dimensions and compatible CFG/precision.
    """
    required = ("STEPS", "CFG_SCALE", "WIDTH", "HEIGHT", "SCHEDULER", "UNET_FP8",
                "VAE_TILING", "OFFLOAD_TEXT_ENCODERS", "POSITIVE_DEFAULT", "NEGATIVE_PROMPT")
    settings = {k: ns[k] for k in required}
    settings.update({"checkpoint": artifact_identity(ns["CKPT"]),
                     "vae": artifact_identity(ns["VAE_SOURCE"]) if ns["VAE_SOURCE"] != ns["CKPT"] else "same_as_checkpoint",
                     "tokenizer": artifact_identity(ns["SD_DIR"] / "tokenizer"),
                     "source_sdxl_sha256": source_hash,
                     "implementation_sha256": {p.name: file_hash(p) for p in
                                               (Path(__file__), Path(__file__).with_name("capture.py"),
                                                Path(__file__).with_name("data.py"))},
                     "versions": {p: importlib.metadata.version(p) for p in
                                  ("torch", "diffusers", "transformers", "numpy", "safetensors", "accelerate")},
                     "device": str(ns["device"]), "compute_dtype": str(ns["dtype"]),
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     "capture": {"module": "unet.conv_out:input", "call": "final",
                                 "branches": ["negative", "positive"], "raw_spatial": True,
                                 "analysis_features": ["spatial_mean", "spatial_max"]},
                     "size_conditioning": {"original": [ns["HEIGHT"], ns["WIDTH"]],
                                           "target": [ns["HEIGHT"], ns["WIDTH"]], "crop": [0, 0]}})

    if settings["STEPS"] < 1 or settings["WIDTH"] % 8 or settings["HEIGHT"] % 8:
        raise ValueError("!!!Invalid sampling steps or image dimensions!!!")
    mode = ns.get("CAPTURE_MODE", "final")
    if mode == "grid":
        settings["capture"] = {"mode": "grid", "sites": list(CAPTURE_SITES),
                               "loops_one_based": list(CAPTURE_LOOPS),
                               "required_unet_calls": 30,
                               "branches": ["negative", "positive"],
                               "raw_spatial": True,
                               "analysis_features": ["spatial_mean", "spatial_max"]}
    return settings


@contextmanager
def generation_lock(root):
    """#### Helper for run_collection() that prevents two collectors from writing the same run simultaneously.
    If its process has stopped, remove the lock before resuming.

    Requires: An existing run directory without an active generation. lock file.
    """
    path = Path(root) / "generation.lock"
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        raise RuntimeError(f"Generation lock exists: {path}.") from None
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(f"pid={os.getpid()}\n")
        yield
    finally:
        path.unlink(missing_ok=True)


def generate_one(ns, sample, embeddings):
    """#### Generates one planned image and captures the activation maps and mean/max features used for rule learning.

    Requires: UNet/VAE, scheduler factory, matching two-branch prompt embeddings, and a planned seed must be loaded corectly. 
    Decoded pixels must be finite.
    Grid mode must use the intended 30 UNet calls and finite intermediate denoising values 
    """

    device, dtype = ns["device"], ns["dtype"]
    unet, vae = ns["unet"], ns["vae"]
    scheduler = ns["make_scheduler"](ns["SCHEDULER"])
    seed = sample["seed"]
    if hasattr(scheduler, "noise_sampler_seed"):
        scheduler.noise_sampler_seed = seed
    gen = torch.Generator("cpu").manual_seed(seed)
    noise = torch.randn((1, unet.config.in_channels, ns["HEIGHT"] // 8, ns["WIDTH"] // 8), generator=gen)
    scheduler.set_timesteps(ns["STEPS"], device=device)
    timesteps = scheduler.timesteps
    grid = ns.get("CAPTURE_MODE", "final") == "grid"
    if grid:
        MultiSiteCapture(unet)
    grid_raw, grid_features, observations = {}, [], []
    takes_generator = "generator" in inspect.signature(scheduler.step).parameters
    text_emb, pooled = embeddings
    time_ids = torch.tensor([[ns["HEIGHT"], ns["WIDTH"], 0, 0, ns["HEIGHT"], ns["WIDTH"]]],
                            device=device, dtype=dtype).repeat(2, 1)
    added_cond = {"text_embeds": pooled, "time_ids": time_ids}
    latents = noise.to(device, dtype) * scheduler.init_noise_sigma
    capture = None
    with torch.no_grad():
        for i, timestep in enumerate(timesteps):
            model_in = scheduler.scale_model_input(torch.cat([latents] * 2), timestep)
            kwargs = {"encoder_hidden_states": text_emb, "added_cond_kwargs": added_cond}
            if grid and i + 1 in CAPTURE_LOOPS:
                with MultiSiteCapture(unet) as capture:
                    predictions = unet(model_in, timestep, **kwargs).sample
                arrays, summary, _ = capture.arrays(i + 1, len(timesteps))
                grid_raw.update(arrays)
                grid_features.append(summary)
                for site, (key, array) in zip(CAPTURE_SITES, arrays.items()):
                    observations.append({"key": key, "module": site, "call": i + 1,
                                         "call_index": i, "final_call": i == len(timesteps) - 1,
                                         "timestep": float(timestep.item()),
                                         "shape": list(array.shape), "dtype": str(array.dtype)})
                del capture
            elif not grid and i == len(timesteps) - 1:
                with FinalHiddenCapture(unet) as capture:
                    predictions = unet(model_in, timestep, **kwargs).sample
            else:
                predictions = unet(model_in, timestep, **kwargs).sample
            negative, positive = predictions.chunk(2)
            guided = negative + ns["CFG_SCALE"] * (positive - negative)
            extra = {"generator": gen} if takes_generator else {}
            latents = scheduler.step(guided, timestep, latents, **extra).prev_sample
        if grid:
            raw, features = grid_raw, np.concatenate(grid_features)
        else:
            raw, features = capture.arrays()
        del model_in, predictions, negative, positive, guided
        decoded = vae.decode(latents.to(vae.dtype) / vae.config.scaling_factor).sample
        if not torch.isfinite(decoded).all():
            raise ValueError("VAE returned non-finite pixels; sample will not be committed.")
        pixels = (decoded / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
        image = Image.fromarray((pixels * 255).round().astype("uint8"))
    metadata = {"call_index": len(timesteps) - 1, "unet_call_count": len(timesteps),
                "timestep": float(timesteps[-1].item()),
                "timesteps": [float(t.item()) for t in timesteps],
                "feature_count": len(features)}
    if grid:
        metadata.update(capture_mode="grid", observations=observations)
    else:
        metadata.update(activation_shape=list(raw.shape), activation_dtype=str(raw.dtype),
                        module="unet.conv_out:input")
    return image, raw, features, metadata


def atomic_numpy(path, array):
    """#### Helper for commit_sample() that saves activation arrays or feature vectors through a temporary file.

    Requires: The array can be NumPy array or dictionary of arrays.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        if isinstance(array, dict):
            np.savez(stream, **array)
        else:
            np.save(stream, array, allow_pickle=False)
    os.replace(temporary, path)


def commit_sample(root, plan, sample, image, raw, features, metadata):
    """#### Saves a generated image, captured maps, pooled features, schema, and final completion receipt.
    Nore: Interrupted samples are regenerated.

    Requires: Matching plan/sample data, valid output paths, and metadata is the captured maps'.
    The new feature schema must match existing schemas
    an existing receipt should not be overwritten with inconsistent artifacts.
    """
    root = Path(root)
    settings = plan["configuration"]["settings"]
    png_info = PngInfo()
    png_info.add_text("neurologic", json.dumps({"sample": sample, "fingerprint": plan["fingerprint"],
                                              "positive_prompt": settings["POSITIVE_DEFAULT"] + sample["custom"],
                                              "negative_prompt": settings["NEGATIVE_PROMPT"],
                                              "capture": metadata}))
    path = safe_path(root, sample["image"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    image.save(temporary, format="PNG", pnginfo=png_info)
    os.replace(temporary, path)
    atomic_numpy(safe_path(root, sample["activation"]), raw)
    atomic_numpy(safe_path(root, sample["features"]), features)
    if isinstance(raw, dict):
        names = []
        for observation in metadata["observations"]:
            for name in feature_names(observation["shape"][1]):
                names.append({**name, "module": observation["module"],
                              "call": observation["call"], "final_call": observation["final_call"]})
        schema = {"capture_mode": "grid", "features": names, "observations": metadata["observations"],
                  "branch_order": ["negative", "positive"], "summary_dtype": "float32"}
    else:
        schema = {"features": feature_names(raw.shape[1]), "activation_shape": list(raw.shape),
                  "branch_order": ["negative", "positive"], "summary_dtype": "float32"}
    schema_path = root / "feature_schema.json"
    if not schema_path.exists():
        atomic_json(schema_path, schema)
    receipt = {"fingerprint": plan["fingerprint"], "sample": sample, **metadata,
               "sha256": {k: file_hash(safe_path(root, sample[k])) for k in ("image", "activation", "features")}}
    atomic_json(root / "records" / (sample["sample_id"] + ".json"), receipt)


def run_collection(ns, prompt_file, run_dir, source_hash, *, max_new=8, max_minutes=150,
                   strict_counts=True):
    """#### Runs or resumes planned image generation and activation collection before manual labeling.

    Requires: CUDA, loaded model settings, valid prompts, and a saved run.
    Model settings need to be consistent and a complete load
    Batch limits must be sensible: max_new=None or a nonnegative integer, and max_minutes positive and finite.
    """
    if ns["device"] != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("USE CUDA!")
    expected_loaded = {"checkpoint": str(ns["CKPT"]), "vae": str(ns["VAE_SOURCE"]),
                       "unet_fp8": ns["UNET_FP8"], "dtype": str(ns["dtype"])}
    if ns.get("LOADED_MODEL_SETTINGS") != expected_loaded:
        raise ValueError("Model settings changed or loading is incomplete.")
    prompts = load_prompts(prompt_file, strict_counts=strict_counts)
    print("Checking model and implementation identities for safe resume...")
    settings = make_settings(ns, source_hash)
    root = Path(run_dir)
    plan = initialize_run(root, prompts, settings)
    started, generated = time.monotonic(), 0
    with generation_lock(root):
        finished = {s["sample_id"] for s, _ in completed_samples(root)}
        last_prompt_id, embeddings = None, None
        for sample in plan["samples"]:
            if sample["sample_id"] in finished:
                continue
            if ((max_new is not None and generated >= max_new)
                    or time.monotonic() - started >= max_minutes * 60):
                break
            try:        # Stop if failed samples.
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = time.monotonic()
                if sample["prompt_id"] != last_prompt_id:
                    embeddings = None
                    prompt = (ns["POSITIVE_DEFAULT"] + sample["custom"]).strip()
                    embeddings = ns["encode_prompts"](prompt, ns["NEGATIVE_PROMPT"].strip())
                    last_prompt_id = sample["prompt_id"]
                image, raw, features, metadata = generate_one(ns, sample, embeddings)
                torch.cuda.synchronize()
                metadata.update({"elapsed_seconds": time.monotonic() - before,
                                 "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                                 "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()})
                commit_sample(root, plan, sample, image, raw, features, metadata)
                del image, raw, features
                generated += 1
                print(f"{sample['sample_id']} seed={sample['seed']} complete ({generated} new this batch)")
            except Exception as error:
                atomic_json(root / "failures" / (sample["sample_id"] + ".json"),
                            {"sample_id": sample["sample_id"], "error": repr(error), "time": time.time()})
                raise
    status = run_status(root)
    status["batch_wall_seconds"] = time.monotonic() - started
    status["new_images_this_batch"] = generated
    atomic_json(root / "collection_status.json", status)
    print(json.dumps(status, indent=2))
    print("Next: prepare_review(), then manually label images. No rules were learned during capture.")
    return status
