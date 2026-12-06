# Page extraction
## Purpose
The page extractor turns a web page into a small tree for an LLM agent: it keeps
text, interactive elements, images and the general structure, and drops
elements with little information. The tree is pseudo-HTML; the agent chooses an
element by its `data-node-id`.

## Inputs
A page can be given as any combination of three sources:

| source | where it comes from | gives |
|---|---|---|
| DOM snapshot | live browser (`PageExtractor.run`), snapshot archiver | structure, text, attributes, layout boxes, computed styles, click handlers, iframe content, current form state |
| HTML | Mind2Web, Aguvis, WebLINX, WebChain `page.html` | structure, text, attributes; boxes only where written into the HTML |
| AX tree | WebChain `ax_tree.json` | accessible role and name, offset size, which elements are exposed |

All sources are read into one node table (`PageTree`), which the rules query.
The structure comes from the richest source present: DOM snapshot, else HTML,
else AX tree.

- **DOM + HTML**: the HTML is a serialization of the same DOM, so it adds
  nothing and is not read.
- **HTML + AX** (WebChain): both carry `data-imean-axt-id`, which joins them.
  An element left out of the AX tree, or with zero offset size, is not shown.
  WebChain captured the AX tree before the HTML and numbers elements in the
  order they appear, so an element numbered above every AX node (an opened
  dropdown, a popup) was added in between and keeps its HTML visibility.
  A control (interactive AX role) without `aria-label` gets its accessible name
  as `aria-label` when its own text does not contain the name, e.g. an icon
  button or an input labelled by a separate `<label>`.
- **AX only**: the AX tree mirrors the HTML elements (`html_tag`) but has no
  text nodes, so the accessible name of a leaf element stands in for its text.
- Chrome's own AX tree (`Accessibility.getFullAXTree`) is not used: next to a
  DOM snapshot it would only add resolved names (`aria-labelledby`,
  `<label for>`) and inherited states.

DOM snapshot details: boxes are moved by the document's scroll offset, so they
are in the coordinates of the viewport screenshot. Each iframe's content is a
separate snapshot document; it is attached under its `<iframe>` element, with
boxes moved to viewport coordinates and cut to the frame. The current state of form fields replaces
the HTML defaults: typed text as `value`, ticked boxes as `checked`, chosen
options as `selected`. Pseudo-elements (`::before`, `::marker`) are left out.

A closed `<select>` shows its chosen option, but options have no box and are
not visible, so the chosen option's text is written as the select's `value`
(every source).

HTML dialects: Mind2Web writes text nodes as `<text>` elements, boxes as
`bounding_box_rect="x,y,w,h"`, click handlers as `is_clickable` and renames some
attributes (`aria_label`, `aria_role`, `input_value`, `input_checked`,
`option_selected`); these are read as the standard signals. The WebLINX import writes the recorded boxes into the same
`bounding_box_rect` attribute. Inline `onclick`, `onmousedown` and `onmouseup`
handlers count as click handlers, and the inline `style` attribute stands in
for computed styles.

## Element ids
Every element in the input and in the pruned tree has a `data-node-id`, so the
two map to each other: an element missing from the output was dropped, or its
surviving descendants took its place. The id is the dataset's element id, as in
the parquet files (`gt_html_element`, `gt_ax_element`):

| source | id |
|---|---|
| DOM snapshot, Mind2Web, Aguvis | `backendNodeId` / `backend_node_id` |
| WebChain HTML and AX tree | `data-imean-axt-id` |
| WebLINX | `data-element-id` |

An element without an id, or with a repeated one, gets `n<index>`.

## Pruning
Every node gets three labels (`labels.py`), each true, false or unknown, since
not every source can tell:

| label | true | false | unknown |
|---|---|---|---|
| visible | complete layout: a box inside the viewport, not hidden by CSS | complete layout: no box, a box outside the viewport, or hidden by CSS; any source: it or an ancestor is a never-rendered tag (`head`, `script`, `style`…), has `display:none` / `visibility:hidden` / `opacity:0`, the `hidden` attribute, is a hidden input, or the AX tree hides it | no layout and nothing hides it |
| interactible | a control (link with `href`, button, form field, option, label, summary), an interactive ARIA role, `tabindex` ≥ 0, `contenteditable`, its own click handler, or a pointer cursor that starts at the element (the parent has another cursor) | none of these and the source records click handlers and cursors (DOM snapshot); always for text, parts of an svg drawing and frames | none of these in HTML or an AX tree, where a JS click handler cannot be ruled out |
| informative | media (`img`, `svg`, `video`, `canvas`, `audio`), a label (`aria-label`, `title`, `alt`, `placeholder`), page structure (headings, lists, tables, forms, landmarks and their roles), a background image, or own visible text | none of these; `aria-hidden` elements (decoration, still shown); text counts as content of its parent and the parts of an svg drawing as part of the svg | never: every source gives enough to decide |

The viewport is the screenshot: a stored page uses the screenshot size (a full
page for Mind2Web), a live page the browser viewport. Complete layout means a
DOM snapshot, Mind2Web pages with boxes, or WebLINX pages with boxes. Text
without its own box (all HTML text except Mind2Web `<text>`) takes the
visibility of its parent element.

The rules (`modification_rules.py`) act only on the labels; unknown is kept:

1. `RemoveInvisible`: remove every subtree in which nothing is visible. Text
   that is not visible is never written.
2. `UnwrapUninformative`: unwrap elements that are neither interactible nor
   informative; their children and text move up to the parent.
3. `MarkInteractible`: write `data-interactible="true"` on interactible
   elements.
4. `KeepAttrs`: keep only useful attributes, cut long values.

The rules only remove and unwrap elements, so every output element is an input
element with the same id. Without a DOM snapshot most plain `div`/`span`
elements are of unknown interactibility and stay, so HTML and AX pages are
pruned far less than DOM snapshots.

## Batch extraction and crops
`uv run page-extractor --parquet data/datasets/<name>/single_step.parquet data/datasets/<name>/multi_step.parquet --output-dir <dir>`
extracts every step of `dataset_import` parquet files (`batch.py`). A step in
several of the given files is extracted once. Output goes to `<dir>/<name>/`
(a relative `<dir>` is resolved against the project root):

- the pruned tree, in the same format as a single extraction, as
  `trees/<trajectory>/<step>.html`;
- crops of elements with visual content from the screenshot as
  `crops/<trajectory>/<step>/<element_id>.png`: media (`img`, `svg`, `video`,
  `canvas`), `role="img"`, and icon-only controls (interactible by the
  interactibility label, not a form field, no text and no image inside);
- each input file as `<file>.parquet` with `tree_path` and `crops` (list of
  `{element_id, crop_path}`), relative to `<dir>/<name>/`. The other path
  columns stay relative to the dataset directory.

Boxes are cut to the screenshot; elements without a box get no crop, so
WebChain (no layout) has none. A step without a page has no tree and no
crops; a step without a screenshot (e.g. WebLINX screenshots marked broken,
which the import leaves out) has an empty crop list.

A step whose tree file exists is skipped and its crops are read from disk, so
an interrupted run continues where it stopped. Delete the output to extract
again after changing the extractor.
