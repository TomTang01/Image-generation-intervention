## 1. Data Structures:

| Files | What they contain |
|---|---|
| `collection_status.json` | progress summary saved at the end of the collection batch |
| `feature_schema` | Explains each feature, for all methods: layer, call, conditioning branch, channel, and mean/max statistic. Maps this condition’s feature indices back to the shared collection. Required to interpret the rules correctly. |
| `configuration.json` | Analysis settings and input identities: predicate budget, candidate depths, minimum leaf size, software versions, hashes, selected feature indices, and sample-receipt hashes. |
| `labels.csv` | Snapshot of the reviewed image labels used for analysis. |
| `sample_plan.json` | Snapshot of the generation plan: prompts, seeds, splits, sample paths, and generation configuration. |
| `records/.json` | completion record per generated image. |


`feature_schema.json`:

- `capture_mode`: `grid`, capturing four UNet sites at four denoising calls.
- `features[]`: ordered candidate features available to this condition.
- `features[].module`: UNet capture location.
- `features[].call`: one-based UNet call: 5, 15, 25, or 30.
- `features[].channel`: zero-based activation channel index.
- `features[].statistic`: `spatial_mean` or `spatial_max` over the channel map.
- `features[].branch`: `negative` or `positive` conditioning; tensor row 0 or 1.
- `features[].final_call`: true at call 30; false at calls 5, 15, and 25.
- `observations[]`: all 16 capture points from the shared collection.
- `observations[].key`: array key inside each raw `.npz` archive.
- `observations[].module`: UNet capture location.
- `observations[].call`: one-based UNet call number.
- `observations[].call_index`: zero-based call index: `call - 1`.
- `observations[].final_call`: whether this is the final UNet call.
- `observations[].timestep`: scheduler timestep at that call.
- `observations[].shape`: raw tensor dimensions: `[2, channels, height, width]`.
- `observations[].dtype`: raw activation storage type, `float16` here.
- `branch_order`: `["negative", "positive"]`, the conditioning row order.
- `summary_dtype`: `float32`, the pooled feature value type.

`labels.csv` — one row per image:

- `sample_id`: unique image identifier.
- `image`: original PNG path, relative to the collection directory.
- `dog`, `cat`, `car`, `tree`, `chair`, `butterfly`: independent visual labels: `present`, `absent`, `uncertain`, or `unlabeled`; the latter two are excluded for that concept.

`sample_plan.json`:

- `fingerprint`: hash identifying the collection configuration.
- `configuration.schema_version`: plan format version.
- `configuration.experiment`: experiment type, `shared_layer_time_grid`.
- `configuration.prompts[]`: prompt records with `id`, `category`, `family`, `custom`, and optional validation/test flags, `test_group`, and `target_concept`.
- `configuration.settings`: generation parameters, prompts, model identities, code hashes, software versions, hardware, capture settings, and size conditioning.
- `configuration.images_per_prompt`: images generated per prompt, currently 8.
- `configuration.split_policy`: rule assigning samples to training, validation, and testing.
- `configuration.split_counts`: regular prompt allocation: 4 train, 2 validation, 2 test.
- `samples[]`: one record per planned image, with the fields below.
- `samples[].sample_id`, `prompt_id`: image and source-prompt identifiers.
- `samples[].category`, `family`, `custom`: prompt category, template family, and custom text.
- `samples[].split`: fixed `train`, `validation`, or `test` assignment.
- `samples[].seed`: saved random generation seed.
- `samples[].image`, `activation`, `features`: PNG, raw-map, and summary-array paths relative to the collection directory.
- `samples[].test_only_prompt`, `validation_only_prompt`: whether the prompt is reserved for that split.
- `samples[].test_group`, `target_concept`: diagnostic group and intended target; null for regular samples.
- `samples_sha256`: hash of the complete sample list.

`<Sample>.json` in records/:

| Contents | Purpose |
|---|---|
| Sample ID, prompt, seed, category, split | Identifies the generated sample |
| Image, activation, and feature paths | Links its three saved files |
| SHA-256 hashes of those files | Detects changed or corrupted files |
| Collection fingerprint | Confirms it belongs to the correct experiment |
| Denoising calls and timesteps | Records the sampling schedule |
| Captured layers, tensor shapes, data types | Documents the activation capture |
| Generation time and peak GPU memory | Records performance |

Warning!: Collection resume uses them to recognize completed images, and analysis uses them to verify the data. Without a record, the workflow treats that sample as incomplete—even if its image and activation files still exist—and may regenerate it when collection resumes.