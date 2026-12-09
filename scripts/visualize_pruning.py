"""Draw a page tree before and after pruning, side by side, as an image.

In the "Before" tree, every element shows its labels: visible, interactible and
informative, and its outline shows whether pruning removes it. Attributes and
text that the output leaves out are struck through. Meant for small pages.

    uv run --with graphviz python scripts/visualize_pruning.py --html page.html -o pruning.png

Examples:
1. weblinx/steps/ldasoxo/005/page.html
2. webchain/steps/26c07020744e4c6cae9ae1f594849766fcb3f194b92619d9034b26c89f0c7b47/000/ax_tree.json
"""

import argparse
import json
from html import escape
from pathlib import Path

from bs4 import NavigableString
from graphviz import Digraph

from page_pruning.constants import ELEMENT_NODE, KEEP_ATTRS, TEXT_NODE
from page_pruning.html_builder import HtmlBuilder
from page_pruning.labels import informative, interactible, rendered, shown
from page_pruning.page_sources import load_page
from page_pruning.pruning import Decision, prune

HIDDEN_ATTRS = {"data-node-id", "data-bounds"}
MAX_VALUE_LEN = 30
RED, ORANGE = "#c62828", "#ef6c00"
OUTLINES = {
    Decision.KEPT: "black",
    Decision.NOT_RENDERED: RED,   # deleted with its subtree
    Decision.NOT_SHOWN: ORANGE,   # dropped
    Decision.NOT_NEEDED: ORANGE,  # unwrapped
}


def visible(tree, node):
    """Rendered and shown: not visible when either is no, unknown when shown is."""
    return shown(tree, node) if rendered(tree, node) else False


# Green and purple match the annotated screenshot's plain and interactible boxes.
LABELS = [
    ("V", "visible", visible, "#00c850"),
    ("I", "interactible", interactible, "#aa00dc"),
    ("N", "informative", informative, "#1e88e5"),
]


def badge(letter, value, color):
    if value is True:
        return f'<td bgcolor="{color}"><font color="white"><b>{letter}</b></font></td>'
    if value is None:
        return f'<td><font color="{color}">{letter}?</font></td>'
    return f'<td><font color="#bbbbbb">{letter}</font></td>'


LEGEND = (
    '<<table border="0" cellspacing="4"><tr>'
    + "".join(badge(letter, True, color) + f"<td>{name}</td>" for letter, name, _, color in LABELS)
    + '<td>grey letter: no, ?: unsure</td></tr>'
    '<tr><td colspan="7">not visible: deleted, unless kept content is inside    '
    'neither interactible nor informative: unwrapped</td></tr>'
    f'<tr><td colspan="7"><font color="{RED}">red outline</font>: deleted with its subtree    '
    f'<font color="{ORANGE}">orange outline</font>: removed or unwrapped    '
    'struck: left out of the output</td></tr></table>>'
)


def short(value):
    value = " ".join(value.split())
    return value if len(value) <= MAX_VALUE_LEN else value[:MAX_VALUE_LEN] + "..."


def attr_row(key, value, struck=False):
    text = escape(f'{key}="{short(value)}"')
    return f"<s>{text}</s>" if struck else text


def text_row(text, struck=False):
    text = f'<i>"{escape(short(text))}"</i>'
    return f"<s>{text}</s>" if struck else text


def box(tree, node, name, rows, outline):
    """A graphviz label: the tag with the node's label badges, then one row per attribute or text."""
    badges = "".join(badge(letter, label_of(tree, node), color) for letter, _, label_of, color in LABELS)
    head = (f'<tr><td><table border="0" cellspacing="1" cellpadding="1"><tr>'
            f'<td><b>&lt;{name}&gt;</b></td>{badges}</tr></table></td></tr>')
    cells = "".join(f'<tr><td align="left">{row}</td></tr>' for row in rows)
    return (f'<<table border="1" cellborder="0" cellspacing="0" cellpadding="3" '
            f'color="{outline}">{head}{cells}</table>>')


def before_label(tree, decisions, node):
    """An input element."""
    kept = decisions[node] is Decision.KEPT
    rows = [attr_row(key, value, struck=not kept or key not in KEEP_ATTRS)
            for key, value in tree.attrs[node].items() if key not in HIDDEN_ATTRS]
    rows += [text_row(tree.texts[child], struck=decisions[child] is not Decision.KEPT)
             for child in tree.children[node]
             if tree.node_types[child] == TEXT_NODE and tree.texts[child].strip()]
    return box(tree, node, tree.tags[node], rows, OUTLINES[decisions[node]])


def after_label(tree, tag):
    """An output element."""
    rows = [attr_row(key, value) for key, value in tag.attrs.items() if key not in HIDDEN_ATTRS]
    text = " ".join(str(child) for child in tag.children if isinstance(child, NavigableString)).strip()
    if text:
        rows.append(text_row(text))
    return box(tree, tree.index_by_id[tag["data-node-id"]], tag.name, rows, OUTLINES[Decision.KEPT])


def element_parent(tree, node):
    """The nearest ancestor element (skipping a frame's document node), or -1."""
    node = tree.parents[node]
    while node != -1 and tree.node_types[node] != ELEMENT_NODE:
        node = tree.parents[node]
    return node


def draw(tree):
    decisions = prune(tree)
    graph = Digraph(
        graph_attr={"label": LEGEND, "labelloc": "b", "fontname": "Helvetica", "fontsize": "11"},
        node_attr={"shape": "plaintext", "fontname": "Helvetica", "fontsize": "10"},
        edge_attr={"arrowsize": "0.6"},
    )
    with graph.subgraph(name="cluster_before") as before:
        before.attr(label="Before", fontsize="14")
        for node in range(tree.total_nodes):
            if tree.node_types[node] == ELEMENT_NODE:
                before.node(f"b_{node}", label=before_label(tree, decisions, node))
                parent = element_parent(tree, node)
                if parent != -1:
                    before.edge(f"b_{parent}", f"b_{node}")
    with graph.subgraph(name="cluster_after") as after:
        after.attr(label="After", fontsize="14")
        for tag in HtmlBuilder(tree, decisions).to_soup().find_all(attrs={"data-node-id": True}):
            name = "a_" + tag["data-node-id"]
            after.node(name, label=after_label(tree, tag))
            parent = tag.find_parent(attrs={"data-node-id": True})
            if parent is not None:
                after.edge("a_" + parent["data-node-id"], name)
    return graph


def main():
    cli = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    cli.add_argument("--dom", type=Path, help="DOM snapshot (JSON).")
    cli.add_argument("--html", type=Path, help="HTML file.")
    cli.add_argument("--ax", type=Path, help="WebChain AX tree (JSON).")
    cli.add_argument("-o", "--output", type=Path, default=Path("pruning.png"),
                     help="Output image; the extension sets the format (default: pruning.png).")
    args = cli.parse_args()
    if not (args.dom or args.html or args.ax):
        cli.error("give at least one of --dom, --html, --ax")

    tree = load_page(
        dom=json.loads(args.dom.read_text(encoding="utf-8")) if args.dom else None,
        html=args.html.read_text(encoding="utf-8", errors="replace") if args.html else None,
        ax=args.ax.read_text(encoding="utf-8") if args.ax else None,
    )
    graph = draw(tree)
    path = graph.render(args.output.with_suffix(""), format=args.output.suffix.lstrip("."), cleanup=True)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
