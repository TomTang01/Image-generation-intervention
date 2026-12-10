"""Generation-time local forest interventions. Decision forest rule Version.

For Tree versions: Search is bounded and can fail. Fail to prove a local negative prediction is not a claim about the final image.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import copy
import hashlib
import json
from pathlib import Path
import torch

import numpy as np

from .capture import CAPTURE_LOOPS, CAPTURE_SITES


@dataclass(frozen=True)
class Node:
    feature: int | None = None
    threshold: float | None = None
    low: Node | None = None
    high: Node | None = None
    label: int | None = None


def reconstruct_tree(rules, feature_count):
    """#### Helper for LocalTree() that rebuilds a saved local tree from its ordered leaf rules.

    Requires: Each predicate must contain a valid integer feature index, finite threshold, and
    binary sign.
    Rules must cover both branches of a nonempty binary tree, preserve original path
    order, and have no conflicting leaves.
    """
    paths = [(tuple(tuple(p) for p in path), int(label))
             for label, clauses in rules.items() for path in clauses]
    for path, _ in paths:
        for p in path:
            if (len(p) != 3 or not isinstance(p[0], int) or not 0 <= p[0] < feature_count
                    or not np.isfinite(p[1]) or p[2] not in (0, 1)):
                raise ValueError(f'Invalid: predicate: {p}')

    def build(rows):
        """#### Helper for reconstruct_tree() that recursively joins shared rule prefixes into decision nodes.

        Requires: Nonempty rows with one shared root predicate, complete branches, and consistent terminal labels
        """
        if any(not p for p, _ in rows):
            return Node(label=rows[0][1])
        heads = {p[0][:2] for p, _ in rows}
        j, t = next(iter(heads))
        return Node(j, float(t),
                    build([(p[1:], c) for p, c in rows if p[0][2] == 0]),
                    build([(p[1:], c) for p, c in rows if p[0][2] == 1]))
    return build(paths)


def nodes(tree):
    """#### Helper for local tree preparation and reporting that visits every decision node and leaf.

    Requires: A finite acyclic Node tree with both children on every non-leaf node.
    """
    yield tree
    if tree.label is None:
        yield from nodes(tree.low)
        yield from nodes(tree.high)


def evaluate(tree, values):
    """#### Helper for LocalTree.intervene() that follows feature comparisons to a present or absent leaf.

    Requires: A complete tree and a value for every feature visited.
    Feature values must be finite
    """
    path = []
    while tree.label is None:
        value = float(values[tree.feature])
        high = value >= tree.threshold
        path.append((tree, high))
        tree = tree.high if high else tree.low
    return tree.label, path


# root-down + bottom-up class collapse
def simplify_tree(tree, bounds=None):
    """#### Prepares local intervention trees by pruning unreachable branches before collapsing same-class subtrees.

    Requires: A complete tree and optional justified feature-domain bounds.
    Each domain must be finite and ordered lower <= upper
    """
    domains = {j: (float(lo), float(hi), True) for j, (lo, hi) in (bounds or {}).items()}

    def prune(n, domain):
        if n.label is not None:
            return n
        lo, hi, inclusive = domain.get(n.feature, (-np.inf, np.inf, True))
        low_ok = lo < n.threshold
        high_ok = hi > n.threshold or (inclusive and hi == n.threshold)
        children = []
        for high, possible, child in ((False, low_ok, n.low), (True, high_ok, n.high)):
            if not possible:
                children.append(None)
                continue
            updated = dict(domain)
            updated[n.feature] = ((max(lo, n.threshold), hi, inclusive) if high else
                                  (lo, min(hi, n.threshold), inclusive if hi < n.threshold else False))
            children.append(prune(child, updated))
        if children[0] is None:
            return children[1]
        if children[1] is None:
            return children[0]
        return Node(n.feature, n.threshold, *children)

    def collapse(n):
        if n.label is not None:
            return n
        low, high = collapse(n.low), collapse(n.high)
        if low.label is not None and low.label == high.label:
            return Node(label=low.label)
        return Node(n.feature, n.threshold, low, high)

    return collapse(prune(tree, domains))


@dataclass(frozen=True)
class InterventionConfig:
    policy: str = 'mild'
    projection: str = 'boundary'
    bounds: dict | None = None
    max_trials: int = 128
    projection_retries: int = 6
    mean_iterations: int = 48
    margin: float = 1e-5
    seed: int = 0
    call_policy: str = 'trained_only'

    def __post_init__(self):
        if self.policy not in ('mild', 'strong') or self.projection not in ('boundary', 'extreme'):
            raise ValueError('Unknown policy or projection.')


###############################NEW#########################################
def tree_call_for(call, policy):
    """#### Helper for ForestIntervention.at_call() that maps a generation call to a trained loop tree.
    1-5 -> 5, 6-15 -> 15, 16-25 -> 25, 26-30 -> 30

    Requires: An integer call from 1 through 30 and policy trained_only or all_calls.
    Vlid Call and policy validation.
    Use interval mapping.
    """
    if policy == 'trained_only':
        return call if call in CAPTURE_LOOPS else None
    else:
        return next(trained for trained in CAPTURE_LOOPS if call <= trained)


def map_key(feature):
    """#### Helper for local feature handling that identifies a feature map by CFG row and channel.

    Requires:
    """
    return (0 if feature['branch'] == 'negative' else 1, feature['channel'])


def summarize_maps(maps, features, used):
    """#### Helper for LocalTree.intervene() that recomputes mean/max features after each activation edit.

    Requires: Nonempty finite maps keyed by CFG row/channel and valid used feature indices
    Summaries in fp32
    """
    pooled = {}
    for key, value in maps.items():
        x = value.astype(np.float32)
        pooled[key] = (float(x.mean()), float(x.max()))
    return {j: pooled[map_key(features[j])][0 if features[j]['statistic'] == 'spatial_mean' else 1]
            for j in used}


def representable_bounds(dtype, bounds):
    """#### Helper for feature projection and reset that rounds activation bounds inward to the map dtype.

    Requires:
    """
    info = np.finfo(dtype)
    lo, hi = bounds if bounds is not None else (-float(info.max), float(info.max))
    lo, hi = max(lo, -float(info.max)), min(hi, float(info.max))
    a, b = np.array(lo, dtype=dtype), np.array(hi, dtype=dtype)
    if float(a) < lo:
        a = np.nextafter(a, np.array(np.inf, dtype=dtype))
    if float(b) > hi:
        b = np.nextafter(b, np.array(-np.inf, dtype=dtype))
    return float(a), float(b)


def project_map(value, statistic, target, bounds=None, iterations=48):
    """#### Helper for LocalTree.intervene() that shifts the mean or adjusts peaks to cross a nearby feature boundary.

    Requires: Finite float16/float32 maps and a finite target inside representable bounds
    Statistic must be spatial_mean or spatial_max. Recheck both summaries after casting/clipping.
    """
    lo, hi = representable_bounds(value.dtype, bounds)
    if not np.isfinite(target) or not lo <= target <= hi:
        return None
    x = value.astype(np.float64)

    def cast(v):
        # clips and casts back 
        return np.clip(v, lo, hi).astype(value.dtype)

    if statistic == 'spatial_max':
        if target < x.max():
            return cast(np.minimum(x, target))
        x.flat[int(x.argmax())] = target
        return cast(x)
    shift = target - float(value.astype(np.float32).mean())
    candidate = cast(x + shift)
    best, error = candidate, abs(float(candidate.astype(np.float32).mean()) - target)

    left = right = shift
    step = max(1.0, abs(shift))
    for _ in range(64):
        if float(cast(x + left).astype(np.float32).mean()) <= target:
            break
        left -= step
        step *= 2
    step = max(1.0, abs(shift))
    for _ in range(64):
        if float(cast(x + right).astype(np.float32).mean()) >= target:
            break
        right += step
        step *= 2
    for _ in range(iterations):
        shift = (left + right) / 2
        candidate = cast(x + shift)
        mean = float(candidate.astype(np.float32).mean())
        if abs(mean - target) < error:
            best, error = candidate, abs(mean - target)
        if mean < target:
            left = shift
        else:
            right = shift
    return best


def project_extreme_map(value, statistic, direction, bounds=None):
    """#### Helper for LocalTree.intervene() that fills a map with its minimum, maximum, or twice its maximum.
    Downward fills use min; upward mean uses max, and upward max uses 2*max. Unrepresentable targets return (None, target).

    Requires: The map must be finite float16/float32, statistic mean/max, and direction -1/+1;
    """
    target = float(value.min()) if direction == -1 else float(value.max())
    if direction == 1 and statistic == 'spatial_max':
        target *= 2

    if not np.isfinite(target) or abs(target) > float(np.finfo(value.dtype).max):
        return None, target
    lo, hi = representable_bounds(value.dtype, bounds)
    candidate = np.full_like(value, np.clip(target, lo, hi))
    return candidate, target


def reset_map(value, statistics, rng, bounds=None):
    """#### Helper for the strong intervention policy that randomly resets a map before mild search.
    Use [min,max] for mean and [min,2*max] for max.

    Requires:
    """
    statistics = set(statistics)
    if not statistics or statistics - {'spatial_mean', 'spatial_max'}:
        raise ValueError('Expected mean/max feature statistics.')
    minimum, maximum = float(value.min()), float(value.max())
    lower = minimum
    upper = maximum * (2 if 'spatial_max' in statistics else 1)
    details = dict(statistics=sorted(statistics), map_min=minimum, map_max=maximum,
                   lower=lower, upper=upper, feasible=False)
    if upper < lower:
        details['reason'] = 'reversed_reset_interval'
        return None, details
    limit = float(np.finfo(value.dtype).max)
    if not np.isfinite([lower, upper]).all() or lower < -limit or upper > limit:
        details['reason'] = 'reset_interval_not_representable'
        return None, details
    if bounds is not None:
        lower, upper = max(lower, bounds[0]), min(upper, bounds[1])
    if lower > upper:
        details['reason'] = 'reset_interval_outside_domain'
        return None, details
    try:
        lower, upper = representable_bounds(value.dtype, (lower, upper))
    except ValueError:
        details['reason'] = 'reset_interval_not_representable'
        return None, details
    candidate = (np.full_like(value, lower) if lower == upper else
                 rng.uniform(lower, upper, value.shape).astype(value.dtype))
    details.update(feasible=True, effective_lower=lower, effective_upper=upper)
    return candidate, details


class LocalTree:
    def __init__(self, saved, features, config):
        self.id, self.module, self.call = saved['id'], saved['module'], saved['call']
        self.features, self.config = features, config
        self.bounds = (config.bounds or {}).get(self.module)
        self.original = reconstruct_tree(saved['rules'], len(features))
        domain = {j: self.bounds for j in range(len(features))} if self.bounds is not None else None
        self.tree = simplify_tree(self.original, domain)
        self.used = sorted({n.feature for n in nodes(self.tree) if n.label is None})

        # Keep original references for domain validation, including features pruned away.
        original_used = {n.feature for n in nodes(self.original) if n.label is None}

        self.keys = sorted({map_key(features[j]) for j in original_used})
        self.reset_keys = sorted({map_key(features[j]) for j in self.used})
        self.reset_statistics = {key: {features[j]['statistic'] for j in self.used
                                       if map_key(features[j]) == key} for key in self.reset_keys}
        self.thresholds = {j: sorted({n.threshold for n in nodes(self.tree) if n.feature == j})
                           for j in self.used}

    def intervene(self, maps, rng, *, observe_only=False):
        """#### On a local positive detection, searches for an accepted negative prediction using mild or strong intervention.
        Failed searches restore the original maps.

        Requires: Finite referenced maps, NumPy RNG.
        """
        original = {k: v.copy() for k, v in maps.items()}
        if any(not np.isfinite(v).all() for v in maps.values()):
            raise ValueError(f'Non-finite activations for {self.id}.')
        if self.bounds is not None:
            lo, hi = self.bounds
            if any((v.astype(np.float64) < lo).any() or (v.astype(np.float64) > hi).any() for v in maps.values()):
                raise ValueError(f'{self.id}: live activations violate configured pruning bounds. '
                                 'Use justified bounds; no silent clipping before detection.')
        features = summarize_maps(maps, self.features, self.used)
        before, _ = evaluate(self.tree, features)
        event = dict(tree_id=self.id, module=self.module, call=self.call, before=before,
                     after=before, status='negative' if before == 0 else 'observed_positive',
                     trials=[], l2=0.0, reset=False, reset_maps=[], before_features=features.copy(),
                     after_features=features.copy())
        if before == 0 or observe_only:
            return original, event
        if self.tree.label == 1:
            event['status'] = 'constant_positive'
            return original, event
        working = dict(original)
        if self.config.policy == 'strong':
            event['reset'] = True
            for key in self.reset_keys:
                candidate, details = reset_map(working[key], self.reset_statistics[key], rng, self.bounds)
                details.update(branch='negative' if key[0] == 0 else 'positive', channel=key[1])
                event['reset_maps'].append(details)
                if candidate is None:
                    event['status'] = 'reset_infeasible'
                    return original, event
                working[key] = candidate
            features = summarize_maps(working, self.features, self.used)
            if evaluate(self.tree, features)[0] == 0:
                return self._success(original, working, event, 'reset_negative')

        _, path = evaluate(self.tree, features)
        exhausted = False

        # Restore every rejected trial. Test single-feature alternatives deepest first, then move up.
        for node, _ in reversed(path):
            j = node.feature
            current = features[j]
            key = map_key(self.features[j])
            edges = [-np.inf, *self.thresholds[j], np.inf]
            intervals = [(a, b) for a, b in zip(edges, edges[1:]) if not a <= current < b]
            intervals.sort(key=lambda ab: min(abs(current - ab[0]), abs(current - ab[1])))
            successful = []
            for a, b in intervals:
                extreme = self.config.projection == 'extreme'
                for retry in range(1 if extreme else self.config.projection_retries):
                    if len(event['trials']) >= self.config.max_trials:
                        exhausted = True
                        break
                    direction = 1 if current < a else -1
                    if extreme:
                        candidate, target = project_extreme_map(
                            working[key], self.features[j]['statistic'], direction, self.bounds)
                    else:
                        edge = a if direction == 1 else b
                        margin = max(self.config.margin, np.finfo(working[key].dtype).eps * max(1, abs(edge))) * 2**retry
                        target = edge + direction * margin
                        if np.isfinite(a) and np.isfinite(b):
                            target = min(max(target, a + (b-a)/4), a + 3*(b-a)/4) if not a < target < b else target
                        if not a <= target < b:
                            break
                        candidate = project_map(working[key], self.features[j]['statistic'], target,
                                                self.bounds, self.config.mean_iterations)
                    trial = dict(feature=j, branch=self.features[j]['branch'],
                                 channel=self.features[j]['channel'], statistic=self.features[j]['statistic'],
                                 target=float(target), retry=retry, feasible=False,
                                 projection=self.config.projection, direction=direction,
                                 map_min=float(working[key].min()), map_max=float(working[key].max()))
                    event['trials'].append(trial)
                    if candidate is None:
                        trial['reason'] = 'target_not_representable_or_outside_domain'
                        break
                    proposed = {**working, key: candidate}
                    values = summarize_maps(proposed, self.features, self.used)
                    label, _ = evaluate(self.tree, values)
                    trial.update(actual=values[j], prediction=label, feasible=bool(a <= values[j] < b))
                    if trial['feasible']:
                        if label == 0:
                            distance = sum(float(np.square(proposed[k].astype(np.float64) - original[k]).sum()) for k in original)
                            successful.append((distance, proposed))
                        break
                if exhausted:
                    break
            if successful:
                _, result = min(successful, key=lambda x: x[0])
                return self._success(original, result, event, 'projected_negative')
            if exhausted:
                break
        event['status'] = 'trial_budget_exhausted' if exhausted else 'no_feasible_negative_found'
        return original, event

    def _success(self, original, result, event, status):
        """#### Helper for LocalTree.intervene() that records an accepted negative prediction and activation-change size.

        Requires: Matching original/result map keys. Verified negative result
        """
        event.update(after=0, status=status,
                     after_features=summarize_maps(result, self.features, self.used),
                     l2=float(np.sqrt(sum(np.square(result[k].astype(np.float64) - original[k]).sum()
                                          for k in original))))
        return result, event


class ForestIntervention:
# Works only for muti-loop multi-layer rule

    def __init__(self, forest_path, schema_path, config=None, *, observe_only=False):
        self.config = config or InterventionConfig()
        self.observe_only = observe_only
        self.forest_path, self.schema_path = Path(forest_path), Path(schema_path)
        self.model = json.loads(self.forest_path.read_text(encoding='utf-8'))
        self.schema = json.loads(self.schema_path.read_text(encoding='utf-8'))
        schema_hash = hashlib.sha256(self.schema_path.read_bytes()).hexdigest()
        features = self.schema['features']
        self.trees = {}
        for saved in self.model['trees']:
            site, call = saved['module'], saved['call']
            local = [features[i] for i in saved['source_feature_indices']]
            if not local or any(f['module'] != site or f['call'] != call or
                                # f['branch'] not in ('negative', 'positive') or
                                f['statistic'] not in ('spatial_mean', 'spatial_max') or
                                not isinstance(f['channel'], int) or f['channel'] < 0 for f in local):
                raise ValueError('Nonlocal or unsupported forest feature.')
            if (site, call) in self.trees:
                raise ValueError('Duplicate local tree.')
            self.trees[site, call] = LocalTree(saved, local, self.config)
        if set(self.trees) != {(s, c) for s in CAPTURE_SITES for c in CAPTURE_LOOPS}:
            raise ValueError('Use multiple_layers_multiple_loops forest.')
        self.events = []
        self.rng = np.random.default_rng(self.config.seed)
        self._active = False

    def _edit(self, value, tree, timestep, actual_call):
        """#### Helper for at_call() that applies a local intervention and copies accepted map changes into the live tensor.

        Requires: A fp16/fp32 [2,C,H,W] tensor for Single image in negative/positive CFG order, with all referenced channels.
        """
        if value.dtype not in (torch.float16, torch.float32):
            raise ValueError('USe float16/float32.')
        maps = {key: value[key[0], key[1]].detach().cpu().numpy().copy() for key in tree.keys}
        edited, event = tree.intervene(maps, self.rng, observe_only=self.observe_only)
        event.update(call=actual_call, tree_call=tree.call, reused_tree=actual_call != tree.call,
                     timestep=float(timestep), shape=list(value.shape), dtype=str(value.dtype))
        self.events.append(event)
        if event['l2'] == 0:
            return value
        result = value.clone()
        for key, candidate in edited.items():
            if not np.array_equal(candidate, maps[key]):
                result[key[0], key[1]] = torch.from_numpy(candidate).to(value.device)
        return result

    @contextmanager
    def at_call(self, unet, call, timestep):
        """#### Observes the four UNet sites for one generation call and applies their selected local trees.
        Hook and projection errors propagate.

        Requires: No Nested intervention hooks.
        """
        tree_call = tree_call_for(call, self.config.call_policy)
        if tree_call is None:
            yield
            return
        self._active = True
        handles, seen = [], set()

        def apply(site, value):
            if site in seen:
                raise ValueError(f'Site executed twice during call {call}: {site}')
            seen.add(site)
            return self._edit(value, self.trees[site, tree_call], timestep, call)

        try:
            for site in CAPTURE_SITES:
                module = unet.get_submodule(site.split(':')[0])
                if site.endswith(':input'):
                    def pre_hook(module, inputs, site=site):
                        return (apply(site, inputs[0]), *inputs[1:])
                    handles.append(module.register_forward_pre_hook(pre_hook))
                else:
                    def hook(module, inputs, output, site=site):
                        if isinstance(output, torch.Tensor):
                            return apply(site, output)
                        if isinstance(output, tuple):
                            return (apply(site, output[0]), *output[1:])
                        if hasattr(output, 'sample'):
                            result = copy.copy(output)
                            result.sample = apply(site, output.sample)
                            return result
                        raise TypeError(f'Unsupported output container at {site}.')
                    handles.append(module.register_forward_hook(hook))
            yield

        finally:
            for handle in handles:
                handle.remove()
            self._active = False

    def report(self):
        """#### Builds the intervention log with tree mapping, simplification counts, detections, and accepted edits.

        Requires: An initialized controller and its forest file.
        """
        return dict(concept=self.model['concept'], config=asdict(self.config),
                    call_mapping=[dict(call=call, tree_call=tree_call_for(call, self.config.call_policy))
                                  for call in range(1, 31)],
                    observe_only=self.observe_only, forest_path=str(self.forest_path.resolve()),
                    forest_sha256=hashlib.sha256(self.forest_path.read_bytes()).hexdigest(),
                    schema_sha256=self.model['source_schema_sha256'],
                    simplification=[dict(tree_id=t.id, original_nodes=len(list(nodes(t.original))),
                                         simplified_nodes=len(list(nodes(t.tree)))) for t in self.trees.values()],
                    events=self.events,
                    summary=dict(observations=len(self.events), detections=sum(e['before'] == 1 for e in self.events),
                                 changed=sum(e['l2'] > 0 for e in self.events),
                                 remaining_positive=sum(e['after'] == 1 for e in self.events)))


def validate_schedule(scheduler, settings, reference_timesteps, *, scheduler_name, steps):
    """#### Checks that advanced generation uses the original training sampler and 30-call timestep sequence.

    Requires: The training sampler, step count, and exact reference timesteps.
    """
    actual = np.asarray(scheduler.timesteps.detach().cpu(), dtype=np.float64)
    if len(actual) != 30 or not np.array_equal(actual, np.asarray(reference_timesteps, dtype=np.float64)):
        raise ValueError('The UNet timesteps differ from the 30-call training schedule.')


def validate_training_settings(current, trained):
    """#### Checks that advanced generation uses the checkpoint and model settings used to learn the rules.

    Requires: Matching dimensions, CFG scale, FP8 setting, compute dtype, and checkpoint SHA-256
    Raises (current messages; braces show runtime values):
    - ValueError: {key} differs from rule-training settings.
    - ValueError: Compute precision differs from rule-training settings.
    - ValueError: Checkpoint differs from the rule-training checkpoint.
    """
    for key in ('WIDTH', 'HEIGHT', 'CFG_SCALE', 'UNET_FP8'):
        if current[key] != trained[key]:
            raise ValueError(f'{key} differs from rule-training settings. Change back to default settings')
    checkpoint = Path(current['CKPT'])
