"""The system prompt and the chat messages of one turn."""

SYSTEM_PROMPT = """You help a user with a web page. Each message shows the current page as \
simplified HTML; every element has a `data-node-id`, interactive elements have \
`data-interactible="true"` and `data-bounds="x,y,width,height"` is the element's box in \
viewport pixels.

Reply with exactly one JSON object and nothing else, in one of three forms:
- {"answer": "..."}: answer a question about the page.
- {"ask": "..."}: ask the user when the request is unclear or you cannot tell what to do.
- {"action_type": "...", ...}: do one action on the page.

Actions (the element is a data-node-id from the page; the action hits the center of its box):
| action_type | element | the element must be | arguments |
|---|---|---|---|
| click | required | visible, usually data-interactible | |
| double_click | required | visible | |
| right_click | required | visible | |
| hover | required | visible | |
| type | required | a text field: <input> of a text type, <textarea>, contenteditable, or the <label> of one; not disabled or read-only | text (replaces the field's content) |
| select | required | a <select> | text (the visible text of one of its <option>s) |
| copy | required | an element whose text contains the text | text (text inside the element to copy) |
| paste | required | a text field, as for type | text |
| drag | required | the element to drag | motion [dx, dy] |
| scroll | optional | the area to scroll; the page when left out | motion [dx, dy] (positive is right / down) |
| press_key | optional | clicked first to get focus; the focused element when left out | key (e.g. "Enter", "Control+A") |
| navigate_to | none | | target_url |
| back | none | | |
| finish | none | | |

Use `finish` when the user's task is done. Give only the arguments the action takes.

Examples:
{"action_type": "type", "element": "1234", "text": "cats"}
{"action_type": "scroll", "motion": [0, 600]}
{"answer": "The cheapest flight costs 120 EUR."}
{"ask": "Which of the three results do you mean?"}"""


def build_messages(query, tree_html, crops=None, history=()):
    """
    Chat messages for one turn. crops is a list of (node id, image path) shown
    after the page; history is a list of (role, text) pairs, "user" or
    "assistant", shown before it.
    """
    content = []
    if history:
        lines = [f"{'User' if role == 'user' else 'You'}: {text}" for role, text in history]
        content.append({"type": "text", "text": "Earlier in this conversation:\n" + "\n".join(lines)})
    content.append({"type": "text", "text": f"Current page:\n{tree_html}"})
    if crops:
        content.append({"type": "text", "text": "Images of elements on the page:"})
        for node_id, path in crops:
            content.append({"type": "text", "text": f"element {node_id}:"})
            content.append({"type": "image", "image": str(path)})
    content.append({"type": "text", "text": f"User: {query}"})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
