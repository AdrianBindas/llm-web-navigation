"""Draw a page tree before and after pruning, side by side, as an image.

In the "Before" tree, nodes are colored by the rule that dropped them and
attributes dropped by KeepAttrs are struck through. Every node shows its
visibility, interactibility and informativeness labels. Meant for small pages.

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

from page_extractor.html_builder import HtmlBuilder
from page_extractor.labels import informativeness, interactibility, visibility
from page_extractor.page_extractor import default_rules
from page_extractor.page_sources import load_page

HIDDEN_ATTRS = {"data-node-id", "data-bounds"}
MAX_VALUE_LEN = 30
# fill, border, border style
STYLES = {
    "kept": ("white", "black", "solid"),
    "RemoveInvisible": ("#fde2e2", "#c62828", "dashed"),
    "UnwrapUninformative": ("#eeeeee", "#757575", "dotted"),
}
OTHER_RULE_STYLE = ("#fff3cd", "#b8860b", "dashed")
# Green and purple match the annotated screenshot's plain and interactible boxes.
LABELS = [
    ("V", "visible", visibility, "#00c850"),
    ("I", "interactible", interactibility, "#aa00dc"),
    ("N", "informative", informativeness, "#1e88e5"),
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
    + '<td>grey letter: no, ?: unknown</td></tr>'
    '<tr><td colspan="7">red dashed: removed (invisible)    grey dotted: unwrapped (uninformative)    '
    'struck: attribute dropped</td></tr></table>>'
)


def node_ids(soup):
    return {tag["data-node-id"] for tag in soup.find_all(attrs={"data-node-id": True})}


def prune(tree):
    """Return the full soup, the pruned soup and {node id: name of the rule that dropped it}."""
    full = HtmlBuilder(tree).to_soup()
    soup = HtmlBuilder(tree).to_soup()
    dropped = {}
    for rule in default_rules():
        before = node_ids(soup)
        soup = rule(soup, tree)
        for node_id in before - node_ids(soup):
            dropped[node_id] = type(rule).__name__
    return full, soup, dropped


def short(value):
    value = " ".join(value) if isinstance(value, list) else " ".join(value.split())
    return value if len(value) <= MAX_VALUE_LEN else value[:MAX_VALUE_LEN] + "..."


def label(tree, tag, style, kept_attrs=None):
    fill, border, border_style = style
    node = tree.index_by_id[tag["data-node-id"]]
    badges = "".join(badge(letter, label_of(tree, node), color) for letter, _, label_of, color in LABELS)
    rows = [f'<tr><td><table border="0" cellspacing="1" cellpadding="1"><tr>'
            f'<td><b>&lt;{tag.name}&gt;</b></td>{badges}</tr></table></td></tr>']
    for key, value in tag.attrs.items():
        if key in HIDDEN_ATTRS:
            continue
        text = escape(f'{key}="{short(value)}"')
        if kept_attrs is not None and key not in kept_attrs:
            text = f"<s>{text}</s>"
        rows.append(f'<tr><td align="left">{text}</td></tr>')
    own_text = " ".join(str(c) for c in tag.children if isinstance(c, NavigableString)).strip()
    if own_text:
        rows.append(f'<tr><td align="left"><i>"{escape(short(own_text))}"</i></td></tr>')
    return (f'<<table border="1" cellborder="0" cellspacing="0" cellpadding="3" '
            f'bgcolor="{fill}" color="{border}" style="{border_style}">{"".join(rows)}</table>>')


def add_tree(graph, soup, prefix, label_of):
    for tag in soup.find_all(attrs={"data-node-id": True}):
        name = prefix + tag["data-node-id"]
        graph.node(name, label=label_of(tag))
        parent = tag.find_parent(attrs={"data-node-id": True})
        if parent is not None:
            graph.edge(prefix + parent["data-node-id"], name)


def draw(tree, full, pruned, dropped):
    pruned_tags = {tag["data-node-id"]: tag for tag in pruned.find_all(attrs={"data-node-id": True})}

    def before_label(tag):
        node_id = tag["data-node-id"]
        if node_id in dropped:
            return label(tree, tag, STYLES.get(dropped[node_id], OTHER_RULE_STYLE))
        return label(tree, tag, STYLES["kept"], kept_attrs=pruned_tags[node_id].attrs)

    graph = Digraph(
        graph_attr={"label": LEGEND, "labelloc": "b", "fontname": "Helvetica", "fontsize": "11"},
        node_attr={"shape": "plaintext", "fontname": "Helvetica", "fontsize": "10"},
        edge_attr={"arrowsize": "0.6"},
    )
    with graph.subgraph(name="cluster_before") as before:
        before.attr(label="Before", fontsize="14")
        add_tree(before, full, "b_", before_label)
    with graph.subgraph(name="cluster_after") as after:
        after.attr(label="After", fontsize="14")
        add_tree(after, pruned, "a_", lambda tag: label(tree, tag, STYLES["kept"]))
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
    graph = draw(tree, *prune(tree))
    path = graph.render(args.output.with_suffix(""), format=args.output.suffix.lstrip("."), cleanup=True)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
