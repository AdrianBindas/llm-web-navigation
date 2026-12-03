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
Loading the dataset will read the dumped parquets from file, in raw format, for subsequent converting.
The data will be pulled from 4 datasets - mind2web, webchain, aguvis, weblinx.

### Convert
Raw data will be converted to 2 differente formats: Single-step and multi-step.
Single-step are data that have query and ground truth to each step. The schema has following fields, one row representing one step:
"id", "trajectory", "origin_id" (id of an original sample from dataset), "step_index" (starting at 0), "dataset", "split", "step_query" (the query over one step), "base_website" (without www and stuff after backslash), "origin_url" (the url step starts at), "language", "tags", "gt_action_type", "gt_element_id", "gt_bbox", "gt_point", "gt_text", "gt_option", "gt_key", "gt_target_url", "gt_direction", "chain_of_thought", screenshot_path", "width", "height", "html_path", "ax_path", "dom_path".

Multi-step data include one query over a whole trajectory with steps as partial checkpoints. The model will be trained on a trajectory_query, optionally supplied with step_query that might offer more precise instructions and history or previous steps in the trajectory. Schema:
"id", "trajectory", "origin_id" (id of an original sample from dataset), "step_index" (starting at 0), "dataset", "split", "trajectory_query" (the query over whole trajectory), "step_query" (the query over one step), "base_website" (without www and stuff after backslash), "step_origin_url" (the url step starts at), "language", "tags", "gt_action_type", "gt_html_element", "gt_dom_element", "gt_ax_element", "bbox", "point", "text", "option", "key", "target_url", "direction", "cot", screenshot_path", "width", "height", "html_path", "ax_path", "dom_path"

Some datasets are not viable for single-step or multi-step, namely limited by their step_query and trajectory_query availability.

Schema will be type checked and also have additional restrictions:
- some action types should have required fields (such as press_key action has filled key field)
- at least one of html_path, ax_path and dom_path is filled
- step indices go in order and do not have gaps
- when "gt_ax_element", "gt_html_element", or "gt_dom_element" is filled, it has to exist in an appropriate tree. viceversa, when tree is filled, has to have gt_element identifier
- when screenshot is available, bbox or point has to be as well. works viceversa too.

Rows that do not follow the restrictions should be output into a separate file.

Output will be three files for each dataset. Single-step, multi-step and invalid (with a suitable schema).


## Verification
Include simple tests.
Main verification step is a simple parquet view (demonstration) that selects rows (using stratified random sampling) from processed data, matches them to the original and prints them to console/file. This demonstration will be stratified, meaning the rows chosen will not be completely random but will include every existing combination of value types. Namely each gt_action_type paired with each website representation (screenshot, dom, ax, html) paired with each dataset and split.