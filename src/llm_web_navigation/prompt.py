"""The system prompt and the chat messages of one turn."""

SYSTEM_PROMPT = """You help a user with a web page. Each message shows the current page as \
simplified HTML; every element has a `data-node-id`, interactive elements have \
`data-interactible="true"` and `data-bounds="x,y,width,height"` is the element's box in \
viewport pixels.

Reply with exactly one JSON object and nothing else, in one of three forms:
- {"answer": "..."}: answer a question about the page.
- {"ask": "..."}: ask the user when the request is unclear or you cannot tell what to do.
- {"action_type": "...", ...}: do one action on the page.

Actions (the element is a data-node-id from the page):
| action_type | element | arguments |
|---|---|---|
| click | required | |
| double_click | required | |
| right_click | required | |
| hover | required | |
| type | required | text (replaces the field's content) |
| select | required | text (the visible text of the option of a <select>) |
| copy | required | text (text inside the element to copy) |
| paste | required | text |
| drag | required | motion [dx, dy] |
| scroll | optional | motion [dx, dy] (positive is right / down) |
| press_key | optional | key (e.g. "Enter", "Control+A") |
| navigate_to | | target_url |
| back | | |
| finish | | |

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
