"""Batch extraction of dataset_import parquet files: tree files and screenshot crops."""

import polars as pl
from PIL import Image

from page_extractor import HtmlBuilder, tree_from_html
from page_extractor.batch import crop_targets, extract_parquets
from page_extractor.page_extractor import apply_rules, default_rules

PAGE = (
    '<html><body>'
    '<img backend_node_id="1" alt="logo" bounding_box_rect="10,10,20,20">'
    '<a backend_node_id="2" href="/home" bounding_box_rect="40,10,20,20"></a>'
    '<a backend_node_id="3" href="/about" bounding_box_rect="70,10,40,20">About</a>'
    '<img backend_node_id="4" alt="cut" bounding_box_rect="90,90,20,20">'
    '<img backend_node_id="5" alt="away" bounding_box_rect="200,10,20,20">'
    '</body></html>'
)


def test_crop_targets_are_images_and_icon_only_controls():
    tree = tree_from_html(
        '<img backend_node_id="1">'
        '<svg backend_node_id="2"></svg>'
        '<i backend_node_id="3" role="img"></i>'
        '<button backend_node_id="4"><svg backend_node_id="5"></svg></button>'
        '<a backend_node_id="6" href="/home"></a>'
        '<a backend_node_id="7" href="/home">Home</a>'
        '<a backend_node_id="8" title="no href"></a>'
        '<input backend_node_id="9" type="button" value="Go">'
    )
    soup = apply_rules(HtmlBuilder(tree).to_soup(), tree, default_rules())
    assert [tag["data-node-id"] for tag in crop_targets(soup, tree)] == ["1", "2", "3", "5", "6"]


def _dataset(tmp_path):
    dataset = tmp_path / "datasets" / "demo"
    step = dataset / "steps" / "t1" / "000"
    step.mkdir(parents=True)
    (step / "page.html").write_text(PAGE, encoding="utf-8")
    Image.new("RGB", (100, 100), "white").save(step / "screenshot.png")
    multi = pl.DataFrame({
        "id": ["t1/000", "t1/001", "t1/002"],
        "trajectory": ["t1", "t1", "t1"],
        "step_index": [0, 1, 2],
        "screenshot_path": ["steps/t1/000/screenshot.png", None, None],
        "html_path": ["steps/t1/000/page.html", "steps/t1/000/page.html", None],
        "ax_path": [None, None, None],
        "dom_path": [None, None, None],
        "trainable": [True, True, False],
    }, schema_overrides={"ax_path": pl.String, "dom_path": pl.String})
    multi.write_parquet(dataset / "multi_step.parquet")
    multi.head(1).drop("trainable").write_parquet(dataset / "single_step.parquet")
    return dataset


def test_extract_parquets_writes_trees_and_crops_per_dataset(tmp_path):
    dataset = _dataset(tmp_path)
    output = tmp_path / "output"

    written = extract_parquets([dataset / "single_step.parquet", dataset / "multi_step.parquet"], output)

    out = output / "demo"
    assert written == [out / "single_step.parquet", out / "multi_step.parquet"]
    multi = pl.read_parquet(out / "multi_step.parquet")
    assert multi.columns[-3:] == ["trainable", "tree_path", "crops"]
    assert multi["tree_path"].to_list() == ["trees/t1/000.html", "trees/t1/001.html", None]
    assert 'data-node-id="3"' in (out / "trees/t1/000.html").read_text(encoding="utf-8")
    # Box 4 is cut to the screenshot; image 5 lies outside it and is pruned.
    crops = [{"element_id": "1", "crop_path": "crops/t1/000/1.png"},
             {"element_id": "2", "crop_path": "crops/t1/000/2.png"},
             {"element_id": "4", "crop_path": "crops/t1/000/4.png"}]
    assert multi["crops"].to_list() == [crops, [], None]
    assert pl.read_parquet(out / "single_step.parquet")["crops"].to_list() == [crops]
    assert Image.open(out / "crops/t1/000/1.png").size == (20, 20)
    assert Image.open(out / "crops/t1/000/4.png").size == (10, 10)
    assert not (dataset / "steps/t1/000/tree.html").exists()


def test_extract_parquets_skips_extracted_steps(tmp_path):
    dataset = _dataset(tmp_path)
    output = tmp_path / "output"
    extract_parquets([dataset / "multi_step.parquet"], output)
    tree = output / "demo" / "trees/t1/000.html"
    tree.write_text(tree.read_text(encoding="utf-8") + "<!-- kept -->", encoding="utf-8")
    (dataset / "steps/t1/000/page.html").unlink()

    extract_parquets([dataset / "multi_step.parquet"], output)

    assert tree.read_text(encoding="utf-8").endswith("<!-- kept -->")
    crops = pl.read_parquet(output / "demo" / "multi_step.parquet")["crops"][0].to_list()
    assert [crop["element_id"] for crop in crops] == ["1", "2", "4"]
