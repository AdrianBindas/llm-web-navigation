# LLM web navigation
## Purpose
A naive baseline that controls a website with a small local LLM. The user types
a request or a question; the model looks at the current page and replies with
one action, an answer or a clarifying question. One user message gets one model
reply. The session runs until the user types `/quit`.

## Running
```
uv run browser-server --headed
uv run web-navigation [--config configs/web_navigation.yaml] [--url <start url>]
```
Every setting is in `configs/web_navigation.yaml`: the browser server and start
URL, the model (Hugging Face id, device, generation settings), whether to send
images, and the output directory.

## Turn
1. The page is read from the browser server (`/snapshot`, `/screenshot`) and
   pruned with `PageExtractor`.
2. Crops of images and icon-only controls (`page_extractor.batch.crop_elements`)
   are added, labelled with their `data-node-id`. A model that does not accept
   images gets none, with a warning at start.
3. The model replies with one JSON object:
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
`tree.html`, `crops/`, `prompt.json` (images as crop paths) and `result.json`
(query, raw reply, parsed reply, browser action, error).
