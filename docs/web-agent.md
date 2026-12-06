# Web agent
## Purpose
A naive baseline that controls a website with a small local LLM. The user types
a request or a question; the model looks at the current page and replies with
one action, an answer or a clarifying question. One user message gets one model
reply. The session runs until the user types `/quit`.

## Running
```
uv run browser-server --headed
uv run web-agent [--config configs/web_agent.yaml] [--url <start url>]
```
Every setting is in `configs/web_agent.yaml`: the browser server and start
URL, the model (Hugging Face id, device, generation settings), whether to send
images, and the output directory.

## Turn
1. The page is read from the browser server (`/snapshot`, `/screenshot`) and
   pruned with `PageExtractor`.
2. Crops of images and icon-only controls (`page_extractor.batch.crop_elements`)
   are added, labelled with their `data-node-id`. A model that does not accept
   images gets none, with a warning at start.
3. The model replies with one JSON object (the system prompt lists every
   action with what its element must be, e.g. a text field for `type`):
   - `{"answer": "..."}`: an answer about the page;
   - `{"ask": "..."}`: a question back to the user;
   - `{"action_type": "...", "element": "<data-node-id>", ...}`: an action from
     `docs/browser.md`, with `element` in place of `point`. The element becomes
     the center of its visible box.
4. The action is checked with `browser.actions.Action` and sent to `/execute`.
   An unreadable reply, an unknown element or a failed action is shown to the
   user; there is no retry.

## History
The model sees earlier messages only while it is asking for clarification:
- after `ask`, the user's message and the question are kept;
- after an error, only the user's message is kept;
- an answer or a successful action clears the history.

## Output
Each turn is written to `<output_dir>/<session time>/<turn>/`: `screenshot.png`,
`annotated.png` (the boxes of the tree drawn on the screenshot, interactible
ones in purple), `tree.html`, `crops/`, `prompt.json` (images as crop paths)
and `result.json` (query, raw reply, parsed reply, the target element as in
the tree, browser action, error, stats). The target element is also printed
under the action or error.

## Stats
After each reply a line shows how long the turn took and the memory used,
e.g.
```
  time 8.21 s: snapshot 0.31, screenshot 0.10, extraction 0.42, llm 4.10 (input 0.05, first token 0.62, 1820 -> 25 tokens, 7.2 tokens/s), execute 3.23 (action 0.12, settle 3.05) | RAM 3.2 GB, GPU peak 8.1 GB
```
`result.json` keeps the same values under `stats` (seconds, GB):

| key | measures |
|---|---|
| `total_s` | the whole turn, from the user's message to the shown reply |
| `snapshot_s`, `screenshot_s` | the browser requests |
| `extraction_s` | pruning the page, crops and the annotated screenshot |
| `llm_s` | the model call: `preprocess_s` (chat template, images, tokenizing) and `generate_s` |
| `first_token_s` | from the start of generation to the first new token |
| `prompt_tokens`, `reply_tokens` | lengths of the input and the reply |
| `tokens_per_s` | generation speed after the first token |
| `execute_s` | the `/execute` request: `action_s` (the action in the browser) and `settle_s` (the wait for the page to settle after it) |
| `ram_gb` | resident memory of the agent process (not Chrome) |
| `gpu_peak_gb` | peak GPU memory of the model call |
