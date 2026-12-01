# Source code documentation

Every package can be imported or run as a step with `uv run <command>`
(or `uv run python -m <package>`). Run any command with `--help` for all options.

## Pipeline
### Page Extractor (`src/page_extractor`)
Opens a URL in Playwright and writes the filtered pseudo-HTML
(`playwright_soup.txt`) and an annotated screenshot
(`images/annotated_screenshot.png`).

```bash
uv run page-extractor https://www.bilibili.com/
uv run page-extractor https://www.bilibili.com/ --html-path out/page.txt --headed
```

### Action Predictor (`src/action_predictor`)
Predicts the next action for a task on the page extractor output and prints it
as JSON. Backends: `random` (default), `openrouter` (needs `OPENROUTER_API`),
`qwen`.

```bash
uv run action-predictor playwright_soup.txt "Search for cats"
uv run action-predictor playwright_soup.txt "Search for cats" --model openrouter
```

## Utils
### Snapshot Archiver (`util/snapshot_archiver`)
A small CLI that attaches to an **already-running Chrome** over the DevTools
Protocol and archives the current page into an organized, domain-grouped corpus
used to test the navigation project. Each capture saves four artifacts and
appends a record to `data/snapshots.json`.

Usage:

1. Launch Chrome with remote debugging enabled (once):
   - Windows: `chrome.exe --remote-debugging-port=9222`
   - macOS: `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --remote-debugging-port=9222`
   - Linux: `google-chrome --remote-debugging-port=9222`
2. Navigate to the page you want to snapshot, then run:

```bash
uv run snapshot-archiver                 # capture the active tab
uv run snapshot-archiver --tab google    # tab whose URL contains "google"
uv run snapshot-archiver --tab 0         # first tab by index
uv run snapshot-archiver --full-page     # full-length screenshot
uv run snapshot-archiver --list          # print the index grouped by domain
```

Attaching never closes your Chrome or its tabs — it only disconnects on exit.

Layout produced:

```
data/
  snapshots.json                         # index, keyed by domain
  snapshots/
    google.com/
      search_20261027-170215/
        screenshot.png                   # PNG of the current viewport (or full page)
        page.html                        # live, rendered HTML (page.content())
        dom_snapshot.json                # CDP DOMSnapshot.captureSnapshot
        metadata.json                    # final URL, title, viewport, user-agent, timestamp
```

Snapshots of the same domain (e.g. `google.com/search`, `google.com/ai`) are
grouped under one domain key. The DOM snapshot matches the shape consumed by
`page_extractor.SnapshotParser`, so an archived page can be replayed through the
existing extraction pipeline.

### Dataset Import (`util/dataset_import`)
Downloads offline datasets and converts them to one shared format, with a
single-turn view (one step per line) and a multi-turn view (one trajectory per
line). Supported: Multimodal-Mind2Web test splits, the WebChain 150-trajectory
test suite and the WebLINX test_iid split.

```bash
uv run dataset-import multimodal-mind2web
uv run dataset-import weblinx                   # ~9 GB of pages and screenshots
uv run dataset-import webchain                  # also fetches HTML / AX trees
uv run dataset-import webchain --skip-download  # reconvert local raw files
```

Layout produced (paths inside the JSONL files are relative to the dataset folder):

```
data/datasets/
  raw/<name>/                       # original downloads (WebChain: fetched/ page cache)
  <name>/
    single_turn.jsonl               # one step record per line
    multi_turn.jsonl                # one trajectory per line, with its step records
    steps/<trajectory>/<step>/
      screenshot.png                # .jpeg for Mind2Web
      page.html
      ax_tree.json                  # WebChain only
```

Records follow `data/data_schema.md`; the full field list is in
`util/dataset_import/common.py`. Single-turn holds only steps whose screenshot,
HTML and target element are known; multi-turn keeps every step.

- `ground_truth.element.element_id` is an element id inside `page.html`:
  `backend_node_id` for Mind2Web, `data-imean-axt-id` for WebChain. WebChain
  elements without a unique id get a new one, written into `page.html`.
- `bbox` (`[x, y, w, h]`) and `point` are in screenshot pixels. Mind2Web
  screenshots are full pages, WebChain screenshots are mostly the viewport.
- `origin_url` is the page the agent starts on; `url` is the page each action
  is performed on.
- Mind2Web records no URLs: `url` is empty and `origin_url` comes from a
  website-to-homepage table, marked with the `inferred_origin_url` tag.
- WebChain URLs opened before the first page action give `origin_url`; URLs
  opened later are `navigate_to` steps (multi-turn only, not trained yet).
  `back` steps have no page state but are included in single-turn.
- WebLINX element ids are the `data-element-id` numbers added to every element
  of `page.html`. The trajectory `query` is the task description; each step's
  `query` is the latest instructor chat message. `language` is `en` or
  `non-en`, detected from the page text. Steps with a `broken` screenshot or a
  target missing from the page are left out of single-turn. Scrollbar drags
  are `scroll` steps without a direction, so they are multi-turn only.
- No dataset has a DOM snapshot, so `dom_path` is always empty and
  `page_extractor` cannot read these pages directly.
