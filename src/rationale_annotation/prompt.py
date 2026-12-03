"""Build annotator messages from a dataset step record (see ``dataset_import.common``)."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from bs4 import BeautifulSoup
from PIL import Image, ImageDraw

# Attribute holding the ground-truth element id in each dataset's page.html.
ID_ATTRIBUTES = {
    "weblinx": "data-element-id",
    "webchain": "data-imean-axt-id",
    "multimodal-mind2web": "backend_node_id",
    "aguvis": "backend_node_id",
}
ACTION_FIELDS = ("text", "option", "key", "target_url", "direction")

SYSTEM_PROMPT = (
    "You write rationales for a web navigation dataset. You are given a user task, "
    "the current web page and the correct next action. In 2-4 sentences, explain why "
    "this action is the right next step: what on the page matters for the task and "
    "how the action moves the task forward. Write in first person, as the agent "
    "reasoning before it acts. Do not mention that the action was given to you, the "
    "red outline, element ids or coordinates. Reply with the rationale only."
)


def describe_action(ground_truth: dict) -> str:
    details = [f'{field}="{ground_truth[field]}"' for field in ACTION_FIELDS if ground_truth.get(field) is not None]
    return " ".join([ground_truth["action_type"], *details])


def element_html(record: dict, dataset_dir: Path, max_chars: int) -> str | None:
    """Outer HTML of the target element, truncated to ``max_chars``."""
    element = record["ground_truth"]["element"]
    if not element or element["element_id"] is None or not record["html_path"]:
        return None
    html = (dataset_dir / record["html_path"]).read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    node = soup.find(attrs={ID_ATTRIBUTES[record["dataset"]]: str(element["element_id"])})
    return str(node)[:max_chars] if node is not None else None


def screenshot_data_url(record: dict, dataset_dir: Path) -> str:
    """Screenshot as a JPEG data URL, with the target element outlined in red."""
    image = Image.open(dataset_dir / record["screenshot"]["path"]).convert("RGB")
    element = record["ground_truth"]["element"]
    if element and element["bbox"]:
        x, y, w, h = element["bbox"]
        ImageDraw.Draw(image).rectangle([x, y, x + w, y + h], outline="red", width=3)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def build_messages(record: dict, dataset_dir: Path, include_screenshot: bool, max_element_chars: int) -> list[dict]:
    lines = [
        f"Task: {record['query']}",
        f"Page URL: {record['url'] or 'unknown'}",
        f"Correct next action: {describe_action(record['ground_truth'])}",
    ]
    target = element_html(record, dataset_dir, max_element_chars)
    if target:
        lines.append(f"Target element:\n{target}")

    content = [{"type": "text", "text": "\n".join(lines)}]
    if include_screenshot and record["screenshot"]:
        content.append({"type": "image_url", "image_url": {"url": screenshot_data_url(record, dataset_dir)}})

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
