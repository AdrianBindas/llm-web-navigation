# Data import and processing
## Purpose
Load existing web-navigation datasets and convert them into one shared schema,
so that models can be trained and evaluated on all of them the same way. The
module is written with Polars, stores its output as parquet files and can be
used from Python or from the command line.

## Datasets
Four datasets are supported: Mind2Web, Aguvis, WebChain and WebLINX. Each can
be downloaded as a small demo subset or in full; the demo subsets together stay
well under 30 GB. An interrupted download resumes where it stopped and never
leaves a broken file behind.

| dataset | demo | full |
|---|---|---|
| Mind2Web (osunlp/Multimodal-Mind2Web) | first shard of each split | all splits (~14 GB) |
| Aguvis (xlangai/aguvis-stage2) | Mind2Web annotations + first Mind2Web train shard | annotations + all Mind2Web train shards |
| WebChain (webagentlab/webchain) | test suite (150 traces) | test suite + all training parts (~190 GB + fetched pages) |
| WebLINX (McGill-NLP/WebLINX-full) | first 10 demonstrations of each split | all demonstrations (videos skipped) |

- **Aguvis** ships only screenshots and annotations of Mind2Web training
  steps. Pages and ground truth come from Mind2Web; Aguvis adds a low-level
  step instruction and a chain of thought (observation and thought).
- **WebChain** pages (HTML and accessibility tree) are hosted outside Hugging
  Face and are fetched per step.


## Requirements
### Output
Every dataset is converted into three files: single-step, multi-step and
invalid. One row is one step; all files share the same column names.

**Single-step** steps have their own instruction (`step_query`) and ground
truth. Columns: `id`, `trajectory`, `origin_id` (id of the original sample),
`step_index` (from 0), `dataset`, `split`, `step_query`, `base_website`
(domain without `www`), `step_origin_url` (page the step starts on),
`language`, `tags`, the ground truth (`gt_action_type`, `gt_html_element`,
`gt_dom_element`, `gt_ax_element`, `gt_bbox`, `gt_point`, `gt_text`, `gt_key`,
`gt_target_url`, `gt_motion`), `chain_of_thought`, the observation
(`screenshot_path`, `width`, `height`) and the page (`html_path`, `ax_path`,
`dom_path`).

**Multi-step** steps belong to a trajectory with one instruction for the whole
task (`trajectory_query`); the step instruction, when present, is extra help.
Columns: all single-step columns plus `trajectory_query`, `errors` and
`trainable`.

**Invalid** holds single-step rows and multi-step trajectories that break a
restriction (see Validation), with the broken restrictions in `errors`.

A step goes to single-step only when the dataset has a real step instruction,
and to multi-step only when it has a task instruction:

| dataset | step instruction | task instruction | single-step | multi-step |
|---|---|---|---|---|
| Mind2Web | - | confirmed task | no | yes |
| Aguvis | low-level instruction | confirmed task | yes | yes |
| WebChain | - | trace query | no | yes |
| WebLINX | latest instructor message | demonstration description | yes | yes |

Supported actions: click, type, hover, press_key, double_click, right_click,
drag, copy, paste, select, scroll, back and navigate_to.

### Attribute specifications
- Bounding boxes (`[x, y, width, height]`), points and motion amounts are
  in screenshot pixels. Motion is a signed `[dx, dy]`; positive is right / down.
- The target element is given by its id inside the stored
  page, the same id the page extractor writes into its output. Each dataset
  has its own id attribute; elements without a unique id get a new one at
  import.
- The target element is mapped to a corresponding element the page extractor
  keeps.


## Validation
The schema is type checked. In addition, a step must follow these
restrictions:
- type, copy, paste and select have a text; press_key a key; navigate_to a
  target URL; scroll and drag a motion, which is not zero;
- a pasted text is visible to the model:
    - For single-step in the step instruction itself
    - For multi-step in: 1. the task instruction or 2. step instructions, text typed or copied during the trajectory history
- the step has a page (in multi-step only actions on an element need one, so
  navigate_to, back and scroll need none);
- a target element exists in its page, and a page given for an action on an
  element has a target element;
- a screenshot of an action on an element comes with a target location, and a
  location with a screenshot;
- the point lies inside the screenshot, the bbox at least partly; a zero-size
  bbox (an element that was not rendered) is left empty;
- in multi-step, step indices go in order without gaps.

Single-step rows breaking a restriction go to the invalid file. A multi-step
trajectory is invalid as a whole only when its step indices have gaps or a
step has no observation at all (no screenshot and no page; navigate_to and
back need none). Other trajectories are kept with each step's `errors`; steps
with errors are not `trainable`: they stay in the history but are not trained
or evaluated on.


## Dataset decisions
**Mind2Web and Aguvis**
- Mind2Web records no URLs: the first step's start URL is inferred from the
  website name and tagged as inferred; later ones stay unknown.
- Mind2Web screenshots show the whole page, not only the viewport.
- Aguvis keeps only the steps it annotated; a trajectory missing a step is
  invalid in multi-step.
- Mind2Web leaves out the trajectories in Aguvis multi-step, so each step is
  stored once and Aguvis, which adds reasoning, has priority. Aguvis must be
  converted first (`convert all` does).

**WebLINX**
- A scroll's motion is the scrolled amount.
- A change of a `<select>` is a select step; its text is the chosen option's
  visible text.
- Page loads caused by a link or form are the effect of the previous action and
  are dropped; a typed URL is a navigate_to step. A submit right after a click
  is that click's effect and is dropped; other submits are an Enter key press.
  Tab switching has no matching action and is dropped.
- Clicks on the page scrollbar are recorded on `<html>`, so they have no
  element target.
- WebLINX records the boxes of the shown elements separately from the page.
  They are written into the stored page so the page extractor can tell what is
  shown, converted from CSS pixels to screenshot pixels with the browser zoom.
  Boxes recorded for another state of the page are not used.

**WebChain**
- The target is found with the recorded CSS selector. On pages with only an
  accessibility tree, the selector is run on the elements the tree mirrors;
  the tree leaves out some elements, so selectors that depend on position are
  not used and the selector must match exactly one element.
- A select action targets the `<select>`, not the chosen option; its text is
  the visible text of the option with the recorded value.
- A drag records only its start, so it has no motion.
- Some recorded locations were computed with the wrong scale on high-DPI
  screenshots; they are recomputed from CSS pixels and the viewport, and
  dropped when the screenshot is not exactly the viewport.
- Elements inside an iframe have no location, since the iframe's place in the
  screenshot is unknown.


## Verification
Unit tests cover the conversion rules and restrictions. The main check is a
view that samples converted rows, matches each to its original sample and
prints both. The sample is stratified: it covers every combination of action
type, page representation (screenshot, HTML, accessibility tree, DOM), dataset
and split.
