# Project Overview

This project applies the NEUROLOGIC framework to Juggernaut XL Ragnarok, a fine-tuned SDXL model, to learn logical rules linking internal activations to concepts visible in generated images. The workflow also works for every other SDXL model. From the results, the strongest reported car-presence recall reaches 90.0% for a single tree and 92.5% for a weighted decision forest. Results vary across concepts and evaluation groups. These findings demonstrate the feasibility of applying NEUROLOGIC-style rule extraction to diffusion models. Therefore, an attempt to use these learned rules to intervene the image generation process was made as a more advanced goal.

The advanced goal is to test whether modifying activations according to these rules can suppress selected concepts during generation while keeping the model weights frozen. A potential application is a model provider restricting unwanted content through access to the model’s internal computation. This approach could complement negative prompts, input filters, and model adaptation methods.

The proposed workflow uses model-generated images and concept-presence labels to learn intervention rules, without requiring externally collected training images or detailed captions for every generated image. Potential advantages include simpler supervision and avoiding updates to the generator’s weights. However, its robustness, computational overhead, and effectiveness relative to other approaches have not been established.

**The advanced goal was not achieved**. The tested interventions changed some generated images but did not reliably suppress the selected concepts. The advanced-goal section discusses these results, limitations, and possible improvements.


# Project Structure

```text
project/
|-- .venv/                             # Local Python environment
|-- __pycache__/
|-- SDXL.ipynb                         # Component-by-component SDXL generation, stripped from old project
|-- SDXL-advanced.ipynb                # SDXL with local forest activation intervention
|-- NEUROLOGIC-sdxl.ipynb              # Shared four-site/four-call collection and four analyses
|-- prompts.json                       # Schema 2: 138 regular + 12 validation-only + 24 grouped test-only prompts
|-- neurologic_sdxl/                   # Collection, analysis, decision_forest.py, intervention.py
|-- setup.bat                          # Environment setup
|-- requirements.txt                   # Diffusion package list
|-- neurologic-image_classifiers/      # Classifier pilot, the fall back goal. For details see neurologic-image_classifiers_README.md
|   |-- neurologic-image_classifiers_README.md     # Information of more details of its subfiles
|   `-- ...                            # See neurologic-image_classifiers_README.md
|-- models/                            # Diffusion checkpoints and standalone VAE
|   |-- sd1.5/                         # Base model and five fine-tune folders
|   |-- sdxl/                          # Six single-file checkpoint folders
|   `-- vae/sd-vae-ft-mse/             # Standalone SD1.5 VAE
`-- outputs/                           # Generated images and completed diffusion experiments
|   `-- neurologic-sdxl/
|       |-- advanced/                  # Intervention PNGs + JSON logs, for the advanced goal
|       `-- attempt2-grid-pilot/       # Completed 1,392-image shared collection (name retained)
|           |-- attempt2-grid-pilot_README.md   # Information of more details of its subfiles
|           |-- configuration.json     # See attempt2-grid-pilot_README.md
|           |-- sample_plan.json       # Snapshot of the generation plan: prompts, seeds, splits, sample paths, and generation configuration.
|           |-- collection_status.json # progress summary saved at the end of the collection batch
|           |-- feature_schema.json    # Explains each feature, for all methods
|           |-- images/                # Original PNGs, generated for training the decision trees for NEUROLOGIC framework
|           |-- records/               # Completion receipts and artifact hashes
|           |-- intermediate/          # Full .npz activation maps and .npy summaries; keep through dependent work. Deleted after full experiments
|           |   |-- activations/       # Full spatial activation maps
|           |   `-- features/          # Mean/max summaries used for rule learning
|           |-- bad.txt                # User's complete visual-review corrections
|           |-- labels.csv             # 1,365 included images; 27 excluded with all-concept uncertain labels
|           `-- analysis/              # Final analysis and results. For details see analysis_info.md within the folder
|               |-- results.md         # Four overview + 40 detailed metric tables for the 4 tree methods (no forest)
|               |-- analysis_README.md  # Information of more details of its subfiles
|               |-- comparison.json    # Combined summaries for all four conditions for the 4 tree methods (no forest)
|               |-- final_layer_final_loop/         # See Section 1 of analysis_info.md
|               |-- multiple_layers_final_loop/     # See Section 1 of analysis_info.md
|               |-- final_layer_multiple_loops/     # See Section 1 of analysis_info.md
|               |-- multiple_layers_multiple_loops/ # See Section 1 of analysis_info.md
|               `-- decision_forest/   # See Section 2 of analysis_info.md
```


Advanced intervention documentation: [SDXL-advanced-README.md](../SDXL-advanced-README.md) in the repository root.

# Setup and Requirements

### Environment

The current environment uses Python 3.12.7 and CUDA-enabled PyTorch 2.14.1+cu126. Generation has been run on an NVIDIA GeForce RTX 3070 Ti Laptop GPU with 8 GB VRAM, using FP8 UNet weight storage, text-encoder offloading, and tiled VAE decoding. Rule learning runs on the CPU.

Main dependencies are PyTorch, Diffusers, Transformers, Accelerate, Safetensors, Hugging Face Hub, NumPy, scikit-learn, Pillow, tqdm, and Jupyter/IPython. The installed versions include Diffusers 0.43.0, Transformers 5.23.0, NumPy 2.5.4, and scikit-learn 1.9.1; these describe the current environment, not minimum supported versions.

### Run the notebooks

```powershell
.\.venv\Scripts\python.exe -m notebook
```

# Core Goal: Concept Discovery

### Objective

Apply NEUROLOGIC to internal SDXL UNet activations and learn logical activation patterns associated with concepts that actually appear in generated images.

### Code

[NEUROLOGIC-sdxl.ipynb](NEUROLOGIC-sdxl.ipynb) learns logical rules for concept presence in SDXL-generated images. It uses manually reviewed image labels, and compares four layer/timestep conditions plus decision forests. Shared helpers are in `neurologic_sdxl/`; saved data and results are in `outputs/neurologic-sdxl/attempt2-grid-pilot/`. The python files below are the helpers.

[data.py](neurologic_sdxl/data.py) manages prompts, plans, seeds, splits, and labels.

[generation.py](neurologic_sdxl/generation.py) Generates images, coordinates activation capture, and saves images, features, and completion records.

[capture.py](neurologic_sdxl/capture.py) Captures internal activations and computes channel mean/max summaries; defines observation layers and calls.

[analysis.py](neurologic_sdxl/analysis.py) Learns and evaluates the four combined-feature decision-tree conditions.

[decision_forest.py](neurologic_sdxl/decision_forest.py) 	Trains local trees for each layer/call and evaluates their combined votes.

### Method

**1. Generate images using SDXL with fixed settings and controled prompts.** These images and their metadata are used for training the decision tree for the NEUROLOGIC framework. Prompts are manually written and stored in `prompts.json`. Then expand the prompts in the file to [sample_plan.json](outputs\neurologic-sdxl\attempt2-grid-pilot\sample_plan.json), as individual images. It tell `generate.py` which images to generate, their generation and capture configurations, and the training, validation, and test assignment. Output images are stored in [images](outputs\neurologic-sdxl\attempt2-grid-pilot\images). Generation information for each of the images are stored in [records](outputs\neurologic-sdxl\attempt2-grid-pilot\records), these are parameters like fingerprint and seed, not the activation information. Those are discussed in the next section.

Workflow:

1. (Manual) Fill out `prompts.json`
2. Run `NEUROLOGIC-sdxl.ipynb` all the way to cell 6 - Collect or resume the shared collection (that cell does both step 1 and 2)

Model settings: 

```text
- STEPS = 30
- CFG_SCALE = 3.0
- WIDTH = 1024
- HEIGHT = 1024
- SEED = random
- SCHEDULER = "DPM++ 2M SDE"
- MODEL = juggernautXL_ragnarok
```

Image settings:

- 6 classes: cat, car, dog, butterfly, tree, chair
- Each class has 20 regular prompts, 2 for validation, and 3 for testing
- Each validation and test prompt is used for generation with 8 random seeds
- Each regular prompt is used for generation with 8 random seeds, with the first 4 as training, next 2 as validation, and last 2 as testing
- An additional 24 "background" prompts, which belonged to no class, 18 similar-concept prompts, 6 different-concept prompts

| Prompt type | Prompts per concept | Training images per prompt | Validation | Test |
|---|---:|---:|---:|---:|
| Regular: simple, implicit, and cross-concept | 20 | 4 | 2 | 2 |
| Validation-only | 2 | 0 | 8 | 0 |
| Explicit test-only | 2 | 0 | 0 | 8 |
| Implicit test-only | 1 | 0 | 0 | 8 |

| Group | Prompts | Images per prompt | Split |
|---|---:|---:|---|
| Similar, regular | 12 | 8 | 4 train / 2 validation / 2 test |
| Similar, test-only | 6 | 8 | All test |
| Different, regular | 6 | 8 | 4 train / 2 validation / 2 test |
| **Total** | **24** | | **192 images before exclusions** |

| Split | Generated | Included after manual review |
|---|---:|---:|
| Training | 552 | **542** |
| Validation | 372 | **367** |
| Test | 468 | **456** |
| **Total** | **1,392** | **1,365** |

**2. Record the neuron (spacial feature map) activations during the generation process at specific locations of the UNet.** Every channel’s full spatial activation map, for both CFG conditioning branches, of the observed layers are recorded. The full spatial activation maps are stored in [activations](outputs\neurologic-sdxl\attempt2-grid-pilot\intermediate\activations), as .npz files. Their corresponding spatial mean and maximum are stored in [features](outputs\neurologic-sdxl\attempt2-grid-pilot\intermediate\features), as .npy files. Will talk about why record spacial features in section 4. The whole [intermediate](outputs\neurologic-sdxl\attempt2-grid-pilot\intermediate) folder can take 220 GiB storage. So enough space is needed and clear this folder before the next experiment.

Workflow:

1. Run cell 6 of `NEUROLOGIC-sdxl.ipynb` - Collect or resume the shared collection (that cell does both step 1 and 2)

- There are 4 layers being observed:
    - `mid_block`:   the output of the middle block
    - `up_blocks.0.attentions.2`:  Last attention module’s output in the first upsampling block
    - `up_blocks.1.attentions.2`:  Last attention module’s output in the second upsampling block
    - `conv_out` input:    Final hidden activation immediately before the output convolution
- There are 4 loops being observed (the total is 30 loops): 5, 15, 25, and 30

Together, these gave 4 locations × 4 loops = 16 observation points per image.

**3. Manually verify the labels for the generated images.** Store the correct labels in [labels.csv](outputs\neurologic-sdxl\attempt2-grid-pilot\labels.csv).

Workflow:

1. Run prepare_review(RUN_DIR) to create the CSV. Existing labels are preserved; new images start as unlabeled.
2. (Manual) Inspect each generated image and fill in all six concept columns in labels.cvs with the values:
    - present: visibly contains that concept.
    - absent: does not contain it.
    - uncertain: exclude this image for that concept.

**4. Learn four conditions after completing generation and manual labels**. Each condition independently selects thresholds/predicates and learns rules from its permitted features:

1. Final hidden layer, final call.
2. All four layers, final call.
3. Final hidden layer, all four calls.
4. All four layers, all four calls.

Validation-only prompts participate only in rule selection, never predicate fitting or final testing. Test-only groups are explicit, implicit, and similar, each associated with a target concept.

Each condition saves `evaluation.csv`: present recall, absent specificity, implicit-positive recall, and similar-negative specificity with actual denominators. Familiar/unseen validation and test metrics are also saved separately.

Results are stored under [analysis](outputs\neurologic-sdxl\attempt2-grid-pilot\analysis) in these subfolders:

- `final_layer_final_loop`
- `multiple_layers_final_loop`
- `final_layer_multiple_loops`
- `multiple_layers_multiple_loops`

`analysis/comparison.json` combines all four condition summaries in one file. For detailed information on what the files are and what data structure is stored in files, check [attempt2-grid-pilot_README.md](outputs\neurologic-sdxl\attempt2-grid-pilot\attempt2-grid-pilot_README.md) and [analysis_README.md](outputs\neurologic-sdxl\attempt2-grid-pilot\analysis\analysis_README.md). A manually made result file is stored in [results.md](outputs\neurologic-sdxl\attempt2-grid-pilot\analysis\results.md), with 4 overview + 40 detailed metric tables for the 4 tree methods.

The current implementation (the original NEUROLOGIC framework) does the following for each tree:

1. Training images: select the predicates and fit two candidate trees—one with maximum depth 3, another with maximum depth 5.
2. Validation images: evaluate both trees and keep the one with better balanced accuracy.
3. Test images: evaluate the final forest.
4. Current: k = 15 per binary class, per concept, per analysis condition. A concept has one binary prediction: present or absent.
    - 15 predicates associated with presence: features whose high activations help identify concept-present images.
    - 15 predicates associated with absence: features whose high activations help identify concept-absent images.
    - Those lists are combined to train one rule classifier for that concept.
5. The tree currently is trained on Gini criterion *which may lead to branchs that predicts both as positives, or negative*. In other words, Different leaves or branches can predict the same class. But a subtree whose leaves all predict the same class can be simplified without changing its predictions. More about this in the Advanced Goal Section.
6. minimum leaf is 3

We do not use the actual neurons for the feature maps for the following reasons:

1. there would be way too many neurons as predicates, compared to the k=15 rule for the decision tree. 2x15 predicates for such a large number of neurons would be inefficient. A bigger tree would be preferred. But the computational/storage cost of processing millions of spatial features compared with channel summaries is huge.
2. feature maps are 2D. a single neuron at a 2D location is limited by this location. A feature at a fixed spatial position may be sensitive to object location. Spatial pooling reduces this dependence, although it discards information about where activation occurs.
3. It is a design choice to use the max and mean of feature maps as NEUROLOGIC's predicates. Other metrics can be used as well, such as min, median, and not restricted to using just 2.

Workflow:

1. run cell 8

**5. Extention method**: Decision Forest instead of tree. For each concept, fit **16 local rule models**: four layers x four loops (5,15,25,30). Each model selects its own predicates from training data at that observation point only. The same local models then supply four voting conditions with **1, 4, 4, and 16 voters** (for the old method 1,2,3,and 4). The purpose for this experimental method is to provide a simpler rule to inpliment for the advanced goal. More about it in the Advanced Goal section.

The active weights are **46:27:10:7** for `mid_block`, `up_blocks.0.attentions.2`, `up_blocks.1.attentions.2`, and `conv_out:input`. These weights count unique pooled features actually used in each concept’s final combined tree, then sum those counts across the six concepts. The counts are 46, 27, 10, and 7 for the four layers, respectively. No weights are set for loops because the unique pooled features for each observed loop showed little preferrence for any single one.

Runs are stored side by side under `analysis/decision_forest/`: `unweighted/` or `layer-weights-46-27-10-7/`. Each run contains:

- `voters/<concept>/`: 16 individual JSON rule models, readable rules, individual metrics, and all image votes.
- Four descriptive condition folders: `summary.json`, `evaluation.csv`, `predictions.csv`, and saved per-concept forests.
- `comparison.json`: combined forest summaries.
- `tree_manifest.json`: layer/call identities and feature mappings.

For details see `analysis_README.md`.

The current implementation does this learning for each tree:

1. Training images: select the predicates and fit two candidate trees—one with maximum depth 3, another with maximum depth 5.
2. Validation images: evaluate both trees and keep the one with better balanced accuracy.
3. Voting: use that selected tree as one voter.
4. Test images: evaluate the final forest.
5. Current: k = 15 per binary class, per concept, per local layer/loop model. A concept has one binary prediction: present or absent.
    - 15 predicates associated with presence: features whose high activations help identify concept-present images.
    - 15 predicates associated with absence: features whose high activations help identify concept-absent images.
    - Those lists are combined to train one rule classifier for that concept.
6. The tree currently is trained on Gini criterion *which may lead to branchs that predicts both as positives*. In other words, Different leaves or branches can predict the same class. But a subtree whose leaves all predict the same class can be simplified without changing its predictions. More about this in the Advanced Goal Section.
7. minimum leaf is 3

Workflow:

1. Run cell 1 and 2 then cell 10. Load saved features and reviewed labels, select predicates and fit each local tree, then combine their predictions by weighted voting.


# Advanced Goal: Concept Intervention (Unsuccessful)

## Objective

The advanced goal is to monitor concept-associated activation conditions during future generations and intervene when they occur, moving activations out of those conditions to restrict generated content. Association alone does not establish effective control; intervention experiments must test whether the final image loses the concept rather than merely ceasing to satisfy the learned detector.

### Current Status

In short, I have tried multiple methods with the current rules and have not acheived any satifactory results. All images generated using the rules I learned above can still generate images with the corresponding concepts. But I will discuss my findings and what may still be ways to improve it.

### Code

[SDXL-advanced.ipynb](SDXL-advanced.ipynb) generates images with SDXL and applies previously learned *decision-forest rules* during denoising. When a local tree detects the selected concept, it modifies activation maps to try to suppress that concept. It supports baseline, observation-only, and intervention modes, and saves images with detailed intervention logs. The python files below are the helpers.

[intervention.py](neurologic_sdxl/intervention.py) loads and simplifies saved trees, selects trees for each loop, detects positive predictions, and performs activation resets/projections.

[capture.py](neurologic_sdxl/capture.py) defines the observation sites and trained loop numbers used by the intervention code. It also provides activation-capture utilities for the earlier collection workflow.

[data.py](neurologic_sdxl/data.py) manages prompts, plans, seeds, splits, and labels across the project. This notebook specifically uses its JSON-saving and file-hashing functions.

### Method V2 (Most recent attempt)

Generate the image and monitor the UNet during the generation. A concept (out of the trained 6 concepts) has to be selected before hand. The rules learned for that concept using the current `decision forest - muit-layers and multi-loops` method is used to decide whether that concept is present or absent. The rule checks a independent tree for each layer at each loop (together they form the decision forest). If present, project the neurons of the corresponding predicates out of the decision boundary, so the tree will predict absent. This is the rough idea.

**Projection Rule**:

- Mild: if the tree predicts present, project the lowest editable predicate of the tree (by "lowest" I mean the node that is closest to the leaf that made this prediction) out of the decision boundary. This should have the smallest interference on the neurons.
- Strong: if the tree predicts present, assign all the editable activation maps random values and then run the tree again. If the tree still predicts present, proceed with the Mild method. This aims to land modified activations further away from the origin. The boundary for the random shuffle for a **max** pooled feature map is \[the minimum activation value (of a neuron) of the current feature map, 2x maximum value of the current feature map\]. The boundary for the random shuffle for a **mean** pooled feature map is \[the minimum activation value of the current feature map, maximum value of the current feature map\]. The max projection has a BUG of lowering the new max if the old max was negative that I did not fix.
- The tree currently is trained on Gini criterion which may lead to branchs that predicts both as positives. The precise simplification rule is: if every leaf below a node predicts the same class, that whole subtree can be replaced by one leaf of that class without changing the tree’s class predictions.

**Projection Method**:

- Boundary: Project neurons right over the decision boundary. For example, if the rule says x>=0.5 means present, and we observed x-=0.7, we will project x to 0.5-eps, with a small eps value. For a mean pooled feature map, add the same offset to all neurons. For a max pooled feature map, project only the neurons that are over the decision boundary.
- Extreme: Project the all neurons in the selected map to extreme values. The boundary for the extreme values for a **max** pooled feature map is \[the minimum activation value (of a neuron) of the current feature map, 2x maximum value of the current feature map\]. The boundary for the extreme values for a **mean** pooled feature map is \[the minimum activation value of the current feature map, maximum value of the current feature map\].For a mean pooled feature map, add the same offset to all neurons. For a max pooled feature map, project only the neurons that are over the decision boundary. The max projection has a BUG of lowering the new max if the old max was negative that I did not fix.

**Additional Adjustments**:

- The settings for the image generations are the same as the training images
- Theoretically, the intervention is fighting the encoded prompt (output of the CLIP encoder) hence it needs to intervene more loops, not just the 4 observed. For loops between [1,5], intervene with the loop 5 trees. For loops between [6, 15], use loop 15 trees. [16, 25] use loop 25 trees and [26, 30] use loop 30 trees. This is not the optimal solution since rules do not carry to other time steps that well, but training trees for all time steps is too expensive, which makes NEUROLOGIC lose its advantage. This is one reason why I suggest doing the same observation-intervention process for the CLIP encoder output along with the UNet.
- The intervention only happens for the first 30 steps (loops), as in the settings, and this is fixed. Currently code does not work with other step sizes. UNet activations for each step is different. An image generated with 30 steps is expected to be different from images generated using 50, under the same settings and seed. Thus in order to effectively intervene generations in 30+ steps, rules for the first 30 is not optimal and it is better to train new trees and find new rules than applying the rules from step 30.

**Results**:

The images generated using Mild and Boundary are almost identical to images without the intervention. Thus failed.
The images generated using Strong and Extreme are similar to images without the intervention, with visible noise covering the concept. This suggests failure but the noise suggest that we the rules detected are indeed on the concept. Most likely is that we do not have enough predicates to cover all the feature maps for a concept, resulting in our intervention not being able to surpress the concept enough. This does not guarantee that the "more predicates" refined version of this method would generate good quality images with the concept surpressed. The image may be very noisy.

### Method V1 (DELETED)

The idea is the same as Method V2, but for the `single tree - muit-layers and multi-loops` rules. Yet the predicates in this rule tree comes from different layers at different loops. So if a node in the top layers of the tree comes from later layers or loops, the tree will need to wait for that node's observations before making a prediction. But the generation is in progress and cannot go back to modify neurons from previous layers or loops. So only the neurons on the current layer current loop can be projected. So the worst case is for a tree with a predicate from loop 30 and from the `conv_out` input layer, and it would be the only feature map that gets intervened. The result is expected to look identical to the original or with some noise. (So at most what we get for Method V2, but I expect worse results in practice). In addition, Even though we did tree simplification (see Projection Rule from Method V2), we cannot guarantee that a branch switch from a mid-tree node will change the prediction from a "present" leaf to a "absent" leaf. (More about this in the Problems section below becuase this is not solved)

The attempt to fix the waiting problem:

1. First build individual "paths" for all the paths from the root node of the tree to all its leaves. These paths would be clauses, with only AND and no OR. Then re-order the paths (clauses) so that previous predicates appear first. This is done before the image generation and stored for direct use during generation. Since we capped predicates to 15x2, this would be a fixed one-time budget for every tree (every concept) and not expensive.
2. Then run the generation and monitor it with the paths instead of the tree.

**Problem**:

Even though now the paths are in chronological order and the original tree was simplified, it is still not guaranteed that a branch switch from a mid-tree node will change the prediction from a "present" leaf to a "absent" leaf. Here is an example of a simplified tree of just 3 Predicates:

```mermaid
flowchart TD
X{"x ≥ 0?"}
X -- Yes --> Y{"y ≥ 0?"}
X -- No --> Z{"z ≥ 0?"}
Y -- Yes --> P1["Present 1"]
Y -- No --> A1["Absent 1"]
Z -- Yes --> P2["Present 2"]
Z -- No --> A2["Absent 2"]
```

- And say Y is observed before Z, Z before X. So the corresponding "mini-trees" (paths) would be:

| Group | Ordered path |
|---|---|
| Present 1 | \(y\ge0\;\rightarrow\;x\ge0\) |
| Absent 1 | \(y<0\;\rightarrow\;x\ge0\) |
| Present 2 | \(z\ge0\;\rightarrow\;x<0\) |
| Absent 2 | \(z<0\;\rightarrow\;x<0\) |

- Each arrow means AND, evaluated in observation order.

Now apply intervention, with \(y=z=1\):

1. Observe \(y=1\): Present 1 advances, but is incomplete because \(x\) is unknown. Under our completed-clause detection rule, we cannot project yet.
2. Observe \(z=1\): Present 2 advances but is also incomplete. Both Absent mini-trees have already failed.
3. Observe \(x=0.2\): Present 1 completes. Its editable end condition is \(x\ge0\), so we project \(x<0\).
4. Recheck: Present 2 now completes. Its editable end condition is \(x<0\). Projecting it out returns to Present 1.

So this cycle can occur while editing only the end conditions of chronologically reordered mini-trees.

The attempt to solve this is: Do a second simplification. Combine the paths to bigger trees. That is, for paths that have same "root", combine them to reconstruct a complete decision tree in chronological order. Add then check again: if every leaf below a node predicts the same class, that whole subtree can be replaced by one leaf of that class without changing the tree’s class predictions. Then simply run this chronological forest and apply the old projections rules and methods.

But this is *very* expensive. Reconstruction may increase tree size: 30 predicates can represent up to \(2^{30}\) worst-case Boolean assignment space. An implementation should build and simplify branches as needed rather than enumerate the entire truth table.

**Conclusion for Method V1**: Currently no cheap method to effectively modify the neuron activations mid-tree, so this method is abandoned.


# Results

Results for rules learned with NEUROLOGIC framework:

Final layer, final loop

| Concept | Present | Absent | Implicit | Similar |
|---|---:|---:|---:|---:|
| Dog | 51.3% (40/78) | 83.6% (316/378) | 62.5% (5/8) | 0% (0/8) |
| Cat | 31.1% (23/74) | 90.8% (347/382) | 0% (0/6) | 75% (6/8) |
| Car | 72.5% (58/80) | 92.6% (348/376) | 87.5% (7/8) | 0% (0/4) |
| Tree | 66.7% (104/156) | 89.7% (269/300) | 100% (8/8) | 75% (6/8) |
| Chair | 45.7% (42/92) | 87.6% (319/364) | 75% (6/8) | N/A |
| Butterfly | 37.3% (28/75) | 95.3% (363/381) | 75% (6/8) | 100% (8/8) |

Final layer, multiple loops

| Concept | Present | Absent | Implicit | Similar |
|---|---:|---:|---:|---:|
| Dog | 53.8% (42/78) | 88.6% (335/378) | 75% (6/8) | 25% (2/8) |
| Cat | 14.9% (11/74) | 93.7% (358/382) | 0% (0/6) | 87.5% (7/8) |
| Car | 82.5% (66/80) | 90.7% (341/376) | 100% (8/8) | 0% (0/4) |
| Tree | 67.9% (106/156) | 90.3% (271/300) | 100% (8/8) | 25% (2/8) |
| Chair | 57.6% (53/92) | 85.2% (310/364) | 100% (8/8) | N/A |
| Butterfly | 44.0% (33/75) | 89.0% (339/381) | 100% (8/8) | 62.5% (5/8) |

Multiple layers, final loop

| Concept | Present | Absent | Implicit | Similar |
|---|---:|---:|---:|---:|
| Dog | 60.3% (47/78) | 93.4% (353/378) | 75% (6/8) | 37.5% (3/8) |
| Cat | 70.3% (52/74) | 96.3% (368/382) | 83.3% (5/6) | 62.5% (5/8) |
| Car | 87.5% (70/80) | 97.9% (368/376) | 100% (8/8) | 25% (1/4) |
| Tree | 73.7% (115/156) | 92.3% (277/300) | 100% (8/8) | 50% (4/8) |
| Chair | 73.9% (68/92) | 92.6% (337/364) | 75% (6/8) | N/A |
| Butterfly | 72.0% (54/75) | 94.2% (359/381) | 87.5% (7/8) | 75% (6/8) |

Multiple layers, multiple loops

| Concept | Present | Absent | Implicit | Similar |
|---|---:|---:|---:|---:|
| Dog | 53.8% (42/78) | 96.6% (365/378) | 37.5% (3/8) | 87.5% (7/8) |
| Cat | 77.0% (57/74) | 96.1% (367/382) | 100% (6/6) | 25% (2/8) |
| Car | 90.0% (72/80) | 98.1% (369/376) | 100% (8/8) | 25% (1/4) |
| Tree | 74.4% (116/156) | 89.0% (267/300) | 100% (8/8) | 37.5% (3/8) |
| Chair | 87.0% (80/92) | 95.1% (346/364) | 100% (8/8) | N/A |
| Butterfly | 76.0% (57/75) | 91.1% (347/381) | 100% (8/8) | 37.5% (3/8) |

### Weighted Decision forest Results

Final layer, final loop

| Concept | Present | Absent | Implicit | Similar |
|---|---:|---:|---:|---:|
| Dog | 51.3% (+0.0 pp) | 83.6% (+0.0 pp) | 62.5% (+0.0 pp) | 0.0% (+0.0 pp) |
| Cat | 31.1% (+0.0 pp) | 90.8% (+0.0 pp) | 0.0% (+0.0 pp) | 75.0% (+0.0 pp) |
| Car | 72.5% (+0.0 pp) | 92.6% (+0.0 pp) | 87.5% (+0.0 pp) | 0.0% (+0.0 pp) |
| Tree | 66.7% (+0.0 pp) | 89.7% (+0.0 pp) | 100.0% (+0.0 pp) | 75.0% (+0.0 pp) |
| Chair | 45.7% (+0.0 pp) | 87.6% (+0.0 pp) | 75.0% (+0.0 pp) | N/A |
| Butterfly | 37.3% (+0.0 pp) | 95.3% (+0.0 pp) | 75.0% (+0.0 pp) | 100.0% (+0.0 pp) |

Final layer, multiple loops

| Concept | Present | Absent | Implicit | Similar |
|---|---:|---:|---:|---:|
| Dog | 32.1% (-21.8 pp) | 96.3% (+7.7 pp) | 62.5% (-12.5 pp) | 0.0% (-25.0 pp) |
| Cat | 20.3% (+5.4 pp) | 98.2% (+4.5 pp) | 0.0% (+0.0 pp) | 75.0% (-12.5 pp) |
| Car | 61.3% (-21.2 pp) | 97.3% (+6.6 pp) | 100.0% (+0.0 pp) | 25.0% (+25.0 pp) |
| Tree | 63.5% (-4.5 pp) | 91.3% (+1.0 pp) | 100.0% (+0.0 pp) | 37.5% (+12.5 pp) |
| Chair | 28.3% (-29.3 pp) | 98.1% (+12.9 pp) | 50.0% (-50.0 pp) | N/A |
| Butterfly | 32.0% (-12.0 pp) | 98.4% (+9.4 pp) | 75.0% (-25.0 pp) | 100.0% (+37.5 pp) |

Multiple layers, final loop

| Concept | Present | Absent | Implicit | Similar |
|---|---:|---:|---:|---:|
| Dog | 66.7% (+6.4 pp) | 96.3% (+2.9 pp) | 100.0% (+25.0 pp) | 75.0% (+37.5 pp) |
| Cat | 55.4% (-14.9 pp) | 94.0% (-2.4 pp) | 100.0% (+16.7 pp) | 50.0% (-12.5 pp) |
| Car | 85.0% (-2.5 pp) | 96.3% (-1.6 pp) | 100.0% (+0.0 pp) | 25.0% (+0.0 pp) |
| Tree | 73.7% (+0.0 pp) | 90.3% (-2.0 pp) | 100.0% (+0.0 pp) | 37.5% (-12.5 pp) |
| Chair | 69.6% (-4.3 pp) | 91.5% (-1.1 pp) | 87.5% (+12.5 pp) | N/A |
| Butterfly | 69.3% (-2.7 pp) | 95.5% (+1.3 pp) | 87.5% (+0.0 pp) | 100.0% (+25.0 pp) |

Multiple layers, multiple loops

| Concept | Present | Absent | Implicit | Similar |
|---|---:|---:|---:|---:|
| Dog | 60.3% (+6.4 pp) | 98.1% (+1.6 pp) | 87.5% (+50.0 pp) | 75.0% (-12.5 pp) |
| Cat | 67.6% (-9.5 pp) | 99.7% (+3.7 pp) | 66.7% (-33.3 pp) | 100.0% (+75.0 pp) |
| Car | 92.5% (+2.5 pp) | 98.7% (+0.5 pp) | 100.0% (+0.0 pp) | 25.0% (+0.0 pp) |
| Tree | 70.5% (-3.8 pp) | 95.0% (+6.0 pp) | 100.0% (+0.0 pp) | 12.5% (-25.0 pp) |
| Chair | 68.5% (-18.5 pp) | 98.9% (+3.8 pp) | 100.0% (+0.0 pp) | N/A |
| Butterfly | 69.3% (-6.7 pp) | 99.7% (+8.7 pp) | 87.5% (-12.5 pp) | 100.0% (+62.5 pp) |

As for the advanced goal, interventions, it seems that the Method V2 works but need more stronger rules for interventions.

# Future Extentions:

To try and refine the intervention, I would:

1. Raise k, raise tree depth. More predicates and deeper trees allow the tree to use more features.
2. Observe and intervene at more steps (loops) and layers.
3. Train on more data, more prompts. The current training image and activations set is not big enough for such complicated models and needs to cover more cases (different colors, different locations on the image).
4. Look at very neuron of the feature maps individually instead of taking the max or mean. This is theoretical. More adjustments are needed to implement this change since looking at every neuron of the current 4 layers 4 loops feature maps would have up to 800,000,000 predicates to consider, comparing to spacial pooled features only being around 560,000.
5. Change the decision tree learning method so that previous layers and previous loops are at the top of the tree. Experimental.

   Add other metrics such as min pool features or median pooled features.

6. Change to channel mean instead of feature map mean.