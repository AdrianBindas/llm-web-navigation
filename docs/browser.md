# Automatic browser
## Purpose and stack
Automated browser for the purpose of navigating websites using LLM. Uses Chrome with Playwright library.
Browser is wrapped in a FastAPI.

## Requirements

### Browser and sessions
- One session at a time. `POST /session` while a session is active is an
  error; the caller ends it with `POST /terminate_session` first.
- Every endpoint other than `POST /session` is an error when no session is
  active.
- A session is a new browser with a fresh context (clean cookies) and stealth
  applied. The start URL is opened with `BrowserSession.open`: wait for
  `load`, a bounded wait for network idle, then a fixed settle delay.
- `POST /terminate_session` closes the browser; the server keeps running.

### Endpoints
POST /session [url] - creates a new session with a given url. New browser window is opened on a given url. Only one session at a time is allowed. Calling POST /session when another is running fails.
GET /snapshot - retrieves the DOM tree of a current webpage and returns it in a page_pruning compatible format.
GET /url - retrieves current url.
GET /screenshot - retrieves screenshot of a page on a viewport and returns it
POST /execute [action] - executes specific action on a website and returns either success or an error message. the action is a nested object specified in a body
POST /terminate_session - stop the current session and terminate browser. wait idle for the start of next session

### Actions
The action input schema is compatible with page_pruning action schema.

| action | point | arguments |
|---|---|---|
| click | required | – |
| double_click | required | – |
| right_click | required | – |
| hover | required | – |
| type | required | text |
| select | required | option (visible text) |
| copy | required | text |
| paste | required | text |
| drag | required | motion `[dx, dy]` |
| scroll | optional | motion `[dx, dy]` |
| press_key | optional | key |
| navigate_to | – | url |
| back | – | – |
| finish | – | – |


- Motion is signed `[dx, dy]` in viewport pixels; positive is right / down.
  It is required for drag and scroll.
- scroll without a point scrolls from the viewport center.
- press_key with a point clicks it first to give it focus. Key names follow
  Playwright (`Enter`, `Control+A`).
- The request body is the action itself. Field names follow the dataset
  schema without the `gt_` prefix: `action_type`, `point`, `text`, `key`,
  `target_url`, `motion`, e.g. `{"action_type": "type", "point": [110, 185],
  "text": "hello"}`. A field the action does not take is an error.
- type replaces the field's content: click the point, select all, type. The
  element at the point must be a text field (or its label).
- select works only on a native `<select>` at the point and picks the option
  by its visible text; anything else is an error, and a missing option lists
  the options there are.
- copy and paste use the real clipboard. copy selects the given text inside
  the element at the point (or its nearest ancestor containing it) and
  presses Ctrl+C; it is an error if the text is not there or does not reach
  the clipboard. paste puts the text on the clipboard and presses Ctrl+V on
  the text field at the point. The clipboard is filled and read in a helper
  tab, so the page itself needs no clipboard access.
- back is an error when there is no earlier page than the start URL.
- finish does nothing and returns success; the session stays open.
- After an action the server waits as when opening a page (network idle,
  then the settle delay) before it returns.

### Targets
An action on an element targets a point `[x, y]` in viewport pixels, the same
pixels as the screenshot. The server does not resolve
DOM nodes: the action hits whatever is at the point, as a real mouse would.
A point outside the viewport is an error.

When the user zooms a headed page (Ctrl +/-), the DOM snapshot boxes, the
screenshot and the viewport are in zoomed pixels, while the mouse takes CSS
pixels. The server divides points and motions by the zoom before it moves the
mouse.

### Page behaviour
- A new tab or popup is ignored; the session stays on its page.
- JavaScript dialogs are dismissed (`confirm` and `prompt` get Cancel).
- Downloads are cancelled.
- Cross-origin iframes run in separate processes and would be missing from
  the snapshot, while the page extractor reads iframe content. Chrome is
  started with site isolation off so their content is captured.

### Browser and launch
- Installed Chrome (`channel="chrome"`), headless by default.
- Headless, the page has the fixed `--viewport` size. Headed, the window
  opens with a page area of that size and the page follows the window when
  the user resizes or zooms it; `/snapshot` returns the current viewport and
  points are checked against it.
- Chrome is started with `--force-device-scale-factor=1`: a headed window on
  a scaled display (e.g. 200 % in Windows) would otherwise report DOM snapshot
  boxes in screen pixels, twice the CSS pixels of the screenshot.
- The server starts with `browser-server`; every option is a command-line
  flag (host, port, headless, viewport). `POST /session` takes only the url.

### Responses
Success is `{"ok": true}`, with the data of `/snapshot` (`snapshot`,
`viewport`, `computed_styles`) and `/url` (`url`). `/execute` adds the seconds
the action took (`action_s`) and the seconds of the wait for the page to
settle after it (`settle_s`). `GET /screenshot` returns
a PNG body. Every error is `{"ok": false, "error": "<message>"}`:

| status | when |
|---|---|
| 200 | an action ran but failed on the page, e.g. `select failed: the element at the point is <p>, not a <select>` |
| 409 | no session is active, or `POST /session` finds one active |
| 422 | an invalid body, e.g. `click requires a point`, `the body is not valid JSON: ...` |
| 500 | Chrome could not start, or the browser failed (snapshot, screenshot, closing) |
| 502 | the start URL of a new session could not be opened; no session is left open |


## Verification
Includes very simple tests on simulated webpages.
