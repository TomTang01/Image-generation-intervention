"""Capture of the final hidden feature map, immediately before conv_out."""
from __future__ import annotations

import numpy as np
import torch


CAPTURE_SITES = ("mid_block", "up_blocks.0.attentions.2",
                 "up_blocks.1.attentions.2", "conv_out:input")
CAPTURE_LOOPS = (5, 15, 25, 30)


class MultiSiteCapture:

    def __init__(self, unet):
        self.modules = [(site, unet.get_submodule(site.split(":")[0]))
                        for site in CAPTURE_SITES]
        self.tensors = {}
        self.handles = []

    def _save(self, site, value):
        """#### Helper for MultiSiteCapture.__enter__() that copies one observed activation tensor to CPU.

        Requires: Each site must be captured ONLY ONCE, and using only float16 or float32 tensors. 
        The input must be a finite [2,C,H,W] tensor in negative/positive CFG order; shape and finiteness are checked elsewhere.
        """
        if value.dtype not in (torch.float16, torch.float32):
            raise ValueError(f"Sees {site}: {value.dtype}. Not fp16 or fp30")
        self.tensors[site] = value.detach().to("cpu").clone()

    def __enter__(self):
        """#### Helper for generate_one() that installs hooks at the four observation sites.

        Requires:
        """
        for site, module in self.modules:
            if site.endswith(":input"):
                def hook(module, inputs, site=site):
                    self._save(site, inputs[0])
                self.handles.append(module.register_forward_pre_hook(hook))
            else:
                def hook(module, inputs, output, site=site):
                    self._save(site, output)
                self.handles.append(module.register_forward_hook(hook))

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """#### Removes capture hooks and checks all four sites were observed.

        Requires: Every requested site need to have runned when the context exits
        """
        for handle in self.handles:
            handle.remove()
        if exc_type is None and set(self.tensors) != set(CAPTURE_SITES):
            raise ValueError("Not all observation sites called.")

    def arrays(self, loop, final_loop):
        """#### Helper for generate_one() that packages four captured maps and their mean/max features for storage.

        Requires: All four tensors must be captured, and finite, and shaped [2,C,H,W]
        """
        raw, summaries, names = {}, [], []
        for site in CAPTURE_SITES:
            value = self.tensors[site].numpy()
            key = f"loop_{loop:02d}__{site.replace('.', '_').replace(':', '_')}"
            raw[key] = value
            summaries.append(summarize(value))
            for name in feature_names(value.shape[1]):
                names.append({**name, "module": site, "call": loop,
                              "final_call": loop == final_loop})
        return raw, np.concatenate(summaries), names


class FinalHiddenCapture:

    def __init__(self, unet):
        self.module = unet.conv_out
        self.tensor = None
        self.calls = 0

    def __enter__(self):
        """#### Helper for generate_one() that installs the final-layer input hook.

        Requires: An initialized capture object and a UNet forward pass inside the context.
        """
        self.handle = self.module.register_forward_pre_hook(self._hook)
        return self

    def _hook(self, module, inputs):
        """#### Helper for FinalHiddenCapture.__enter__() that copies the final hidden activation map to CPU.

        Requires: The first input must be fp16/fp32 with shape [2,C,H,W] in negative/positive CFG order.
        No Repeated hook calls.
        """
        value = inputs[0]
        if value.ndim != 4 or value.shape[0] != 2:
            raise ValueError("Expected [negative, positive] CFG tensor with shape [2,C,H,W].")
        if value.dtype not in (torch.float16, torch.float32):
            raise ValueError(f"{value.dtype}. Need fp16 or fp32")

        self.tensor = value.detach().to("cpu").clone()
        self.calls += 1

    def __exit__(self, exc_type, exc_value, traceback):
        """#### removes the final-layer capture hook.

        Requires: __enter__() must already have installed the hook.
        """
        self.handle.remove()

    def arrays(self):
        """#### Helper for generate_one() that returns the final hidden map and pooled features.

        Requires: A successful capture must exist before accessing self.tensor.numpy().
        """
        raw = self.tensor.numpy()
        if not np.isfinite(raw).all():
            raise ValueError("Here")
        return raw, summarize(raw)


def summarize(raw):
    """#### Computes channel mean/max features from captured activation maps for rule learning.

    Requires: Finite activations shaped [2,C,H,W] in negative/positive CFG order, nonempty spatial dimensions.
    """
    values = np.asarray(raw, dtype=np.float32)
    return np.stack([values.mean(axis=(2, 3)), values.max(axis=(2, 3))], axis=1).reshape(-1)


def feature_names(channels):
    """#### Helper for capture arrays() and commit_sample() that names each CFG/channel mean/max feature.

    Requires: A positive integer channel count matching the captured map
    """
    return [{"module": "unet.conv_out:input", "call": "final", "branch": branch,
             "statistic": statistic, "channel": channel}
            for branch in ("negative", "positive")
            for statistic in ("spatial_mean", "spatial_max")
            for channel in range(channels)]
