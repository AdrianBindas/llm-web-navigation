# Source code documentation

Every package can be imported or run as a step with `uv run <command>`
(or `uv run python -m <package>`). Run any command with `--help` for all options.

## Pipeline
### Page Extractor (`src/page_extractor`)
Opens a URL in Playwright, or reads a stored page (any combination of a DOM
snapshot, HTML and a WebChain AX tree), and writes the filtered pseudo-HTML
(`playwright_soup.txt`) and an annotated screenshot
(`images/annotated_screenshot.png`). Every element keeps a `data-node-id`, the
dataset's element id. Inputs and ids: `docs/page-extraction.md`; labels and
pruning rules: `docs/page-extractor-spec.md`.

```bash
uv run page-extractor https://www.bilibili.com/
uv run page-extractor https://www.bilibili.com/ --html-path out/page.txt --headed
uv run page-extractor --html page.html --ax ax_tree.json --screenshot screenshot.png
```

### Action Predictor (`src/action_predictor`)
Predicts the next action for a task on the page extractor output and prints it
as JSON. Backends: `random` (default), `openrouter` (needs `OPENROUTER_API`),
`qwen`.

```bash
uv run action-predictor playwright_soup.txt "Search for cats"
uv run action-predictor playwright_soup.txt "Search for cats" --model openrouter
```

### Dataset Import (`util/dataset_import`)
Downloads offline datasets (Mind2Web, Aguvis, WebChain, WebLINX) and converts
them with Polars to one shared step schema, written as single-step, multi-step
and invalid parquet files. Specification: `docs/data-processing.md`.

```bash
uv run dataset-import download all              # demo subsets; --full for whole datasets
uv run dataset-import convert all               # or e.g. convert weblinx
uv run dataset-import view all --output view.txt  # stratified sample next to raw samples
```

Layout produced (paths inside the parquet files are relative to the dataset folder):

```
data/datasets/
  raw/<name>/                       # original downloads (WebChain: fetched/ page cache)
  <name>/
    single_step.parquet             # steps with a step query
    multi_step.parquet              # trajectories with a trajectory query; errors, trainable per step
    invalid.parquet                 # steps breaking a restriction, with view and errors
    steps/<trajectory>/<step>/
      screenshot.png                # .jpeg for Mind2Web
      page.html
      ax_tree.json                  # WebChain only
```

The schema and the restrictions are in `util/dataset_import/common.py`.

- `gt_html_element` / `gt_ax_element` are element ids inside the stored trees:
  `backend_node_id` for Mind2Web and Aguvis, `data-imean-axt-id` for WebChain,
  `data-element-id` (numbers added to every element) for WebLINX.
- `gt_bbox` (`[x, y, w, h]`), `gt_point` and `gt_motion` (`[dx, dy]`) are
  in screenshot pixels. Mind2Web screenshots are full pages, WebChain
  screenshots are mostly the viewport.
- Mind2Web records no URLs: the first step's `step_origin_url` comes from a
  website-to-homepage table, marked with the `inferred_origin_url` tag.
- WebLINX `language` is `en` or `non-en`, detected from the page text.
- WebLINX `page.html` holds the recorded boxes of the elements shown in the
  screenshot as `bounding_box_rect`, like Mind2Web pages.
- No dataset has a DOM snapshot, so `dom_path` is always empty;
  `page_extractor` reads the HTML and AX tree instead.
