# Data import and processing
## Purpose and stack
The purpose is to load existing dataset on automated web browsing. Then convert the datasets into one shared schema.
Is written in Polars library, manipulating with parquet files.
Is a module runnable with import or with uv run.


## Requirements
### Download and load
Downloading datasets will be limited to smaller demo indices/splits. Module will support downloading a dataset, and loading + converting a dataset.
Download will leverage huggingface library and allow downloading both demo and full dataset.
If download fails, it must resume where it ended, making sure no file gets broken due to unfinished download.
Loading the dataset will read the downloaded files in their native raw format (parquet, json, html) into Polars frames, for subsequent converting.
The data will be pulled from 4 datasets - mind2web, webchain, aguvis, weblinx.

Demo and full contents (the demo downloads stay well under 30 GB):

| dataset | demo | full |
|---|---|---|
| mind2web (osunlp/Multimodal-Mind2Web) | first parquet shard of each split | all splits (~14 GB) |
| aguvis (xlangai/aguvis-stage2) | Mind2Web-L3 annotations + first Mind2Web train shard | annotations + all Mind2Web train shards |
| webchain (webagentlab/webchain) | `test_suite_150` (150 traces) | test suite + all `seed_sft` parts (~190 GB + fetched pages) |
| weblinx (McGill-NLP/WebLINX-full) | first 10 demonstrations of each split | all demonstrations (videos skipped) |

Aguvis ships only screenshots, so it is joined with the Mind2Web train split (on `<annotation_id>-<action_uid>`), which provides the pages and ground truth. Aguvis adds the low-level instruction (`step_query`) and observation + thought (`chain_of_thought`). Mind2Web shards are shared between the two datasets.

WebChain HTML and AX trees are hosted outside Hugging Face and fetched per step. WebChain has no natural-language step instruction: `richLink` only holds URLs of opened pages and `title` is an auto-generated action label (e.g. "Click Done"). Whether `title` should serve as `step_query` is not decided yet.

### Convert
Raw data will be converted to 2 different formats: Single-step and multi-step. Both share one set of column names; one row represents one step.

Single-step are data that have query and ground truth to each step. Schema:
"id", "trajectory", "origin_id" (id of an original sample from dataset), "step_index" (starting at 0), "dataset", "split", "step_query" (the query over one step), "base_website" (without www and stuff after backslash), "step_origin_url" (the url step starts at), "language", "tags", "gt_action_type", "gt_html_element", "gt_dom_element", "gt_ax_element", "gt_bbox", "gt_point", "gt_text", "gt_option", "gt_key", "gt_target_url", "gt_direction", "chain_of_thought", "screenshot_path", "width", "height", "html_path", "ax_path", "dom_path".

Multi-step data include one query over a whole trajectory with steps as partial checkpoints. The model will be trained on a trajectory_query, optionally supplied with step_query that might offer more precise instructions and history or previous steps in the trajectory. Schema: all single-step columns plus "trajectory_query" (the query over whole trajectory).

A step goes to single-step only when the dataset provides a real step_query, and to multi-step only when it provides a trajectory_query:

| dataset | step_query | trajectory_query | single-step | multi-step |
|---|---|---|---|---|
| mind2web | - | confirmed task | no | yes |
| aguvis | low-level instruction | confirmed task | yes | yes |
| webchain | - | trace query | no | yes |
| weblinx | latest instructor message | demonstration description | yes | yes |

Element identifiers are the ids of the target element inside the stored page (`backend_node_id` for Mind2Web and Aguvis, `data-imean-axt-id` for WebChain HTML and AX tree, `data-element-id` for WebLINX). No dataset provides a DOM tree separate from HTML, so `dom_path` and `gt_dom_element` stay empty.

Schema will be type checked and also have additional restrictions:
- some action types should have required fields (such as press_key action has filled key field)
- at least one of html_path, ax_path and dom_path is filled
- step indices go in order and do not have gaps (multi-step only)
- when "gt_ax_element", "gt_html_element", or "gt_dom_element" is filled, it has to exist in an appropriate tree. viceversa, when tree is filled, has to have gt_element identifier
- when screenshot is available, bbox or point has to be as well. works viceversa too.

The element and screenshot restrictions apply only to actions that target an element: click, type, hover, select, double_click, right_click, drag, paste.

Rows that do not follow the restrictions should be output into a separate file. In multi-step, a trajectory with any invalid step is invalid as a whole.

Output will be three files for each dataset. Single-step, multi-step and invalid (with a suitable schema).
The invalid file has all multi-step columns plus "view" (single_step or multi_step) and "errors" (names of the broken restrictions).


## Verification
Include simple tests.
Main verification step is a simple parquet view (demonstration) that selects rows (using stratified random sampling) from processed data, matches them to the original and prints them to console/file. This demonstration will be stratified, meaning the rows chosen will not be completely random but will include every existing combination of value types. Namely each gt_action_type paired with each website representation (screenshot, dom, ax, html) paired with each dataset and split.
