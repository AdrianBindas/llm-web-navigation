"""Import Multimodal-Mind2Web (osunlp/Multimodal-Mind2Web) test splits.

Each source row is one step: raw HTML, a full-page screenshot, the operation
and the ground-truth element (``pos_candidates``). Steps are grouped into
trajectories by ``annotation_id``. Every element in the HTML carries a
``backend_node_id``, which is used as the element id.

The dataset records no URLs: ``origin_url`` is inferred from the website name
(and tagged as such), and step URLs stay unknown.
"""

from __future__ import annotations

import io
import json
import logging
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

from .common import (
    INFERRED_ORIGIN_TAG,
    base_website,
    ground_truth,
    relative,
    step_dir,
    write_views,
)

logger = logging.getLogger(__name__)

REPO_ID = "osunlp/Multimodal-Mind2Web"
SPLITS = ("test_task", "test_website", "test_domain")
LANGUAGE = "en"

# Homepage of each website in the test splits. Mind2Web records only the
# website name, so the start URL is inferred from it.
HOMEPAGES = {
    "aa": "https://www.aa.com/",
    "accuweather": "https://www.accuweather.com/",
    "adoptapet": "https://www.adoptapet.com/",
    "agoda": "https://www.agoda.com/",
    "airbnb": "https://www.airbnb.com/",
    "akc.org": "https://www.akc.org/",
    "allrecipes": "https://www.allrecipes.com/",
    "amazon": "https://www.amazon.com/",
    "amctheatres": "https://www.amctheatres.com/",
    "amtrak": "https://www.amtrak.com/",
    "apartments": "https://www.apartments.com/",
    "apple": "https://www.apple.com/",
    "babycenter": "https://www.babycenter.com/",
    "bbb.org": "https://www.bbb.org/",
    "bestbuy": "https://www.bestbuy.com/",
    "bookdepository": "https://www.bookdepository.com/",
    "booking": "https://www.booking.com/",
    "budget": "https://www.budget.com/",
    "ca.gov": "https://www.ca.gov/",
    "cabelas": "https://www.cabelas.com/",
    "careers.walmart": "https://careers.walmart.com/",
    "cargurus": "https://www.cargurus.com/",
    "carmax": "https://www.carmax.com/",
    "carnival": "https://www.carnival.com/",
    "cars": "https://www.cars.com/",
    "coinmarketcap": "https://coinmarketcap.com/",
    "cookpad": "https://cookpad.com/",
    "coursera.org": "https://www.coursera.org/",
    "craigslist.org": "https://www.craigslist.org/",
    "cvs": "https://www.cvs.com/",
    "delta": "https://www.delta.com/",
    "discogs": "https://www.discogs.com/",
    "dmv.virginia.gov": "https://www.dmv.virginia.gov/",
    "drugs": "https://www.drugs.com/",
    "epicurious": "https://www.epicurious.com/",
    "espn": "https://www.espn.com/",
    "eventbrite": "https://www.eventbrite.com/",
    "exploretock": "https://www.exploretock.com/",
    "extraspace": "https://www.extraspace.com/",
    "fedex": "https://www.fedex.com/",
    "finance.google": "https://www.google.com/finance/",
    "finance.yahoo": "https://finance.yahoo.com/",
    "flightaware": "https://www.flightaware.com/",
    "foxsports": "https://www.foxsports.com/",
    "gamestop": "https://www.gamestop.com/",
    "glassdoor": "https://www.glassdoor.com/",
    "gov.uk": "https://www.gov.uk/",
    "health.usnews": "https://health.usnews.com/",
    "healthgrades": "https://www.healthgrades.com/",
    "healthline": "https://www.healthline.com/",
    "hiring.amazon": "https://hiring.amazon.com/",
    "ign": "https://www.ign.com/",
    "ikea": "https://www.ikea.com/us/en/",
    "imdb": "https://www.imdb.com/",
    "indeed": "https://www.indeed.com/",
    "jetblue": "https://www.jetblue.com/",
    "justice.gov": "https://www.justice.gov/",
    "kayak": "https://www.kayak.com/",
    "kbb": "https://www.kbb.com/",
    "koa": "https://koa.com/",
    "kohls": "https://www.kohls.com/",
    "landwatch": "https://www.landwatch.com/",
    "last.fm": "https://www.last.fm/",
    "linkedin": "https://www.linkedin.com/",
    "macys": "https://www.macys.com/",
    "marriott": "https://www.marriott.com/",
    "mayoclinic.org": "https://www.mayoclinic.org/",
    "mbta": "https://www.mbta.com/",
    "menards": "https://www.menards.com/",
    "movoto": "https://www.movoto.com/",
    "nba": "https://www.nba.com/",
    "new.mta.info": "https://new.mta.info/",
    "newegg": "https://www.newegg.com/",
    "nfl": "https://www.nfl.com/",
    "nyc": "https://www.nyctourism.com/",
    "ohio.gov": "https://ohio.gov/",
    "ohiomeansjobs.ohio.gov": "https://ohiomeansjobs.ohio.gov/",
    "osu.edu": "https://www.osu.edu/",
    "petfinder": "https://www.petfinder.com/",
    "pinterest": "https://www.pinterest.com/",
    "qatarairways": "https://www.qatarairways.com/",
    "recreation.gov": "https://www.recreation.gov/",
    "redbox": "https://www.redbox.com/",
    "reddit": "https://www.reddit.com/",
    "redfin": "https://www.redfin.com/",
    "rei": "https://www.rei.com/",
    "rentalcars": "https://www.rentalcars.com/",
    "resy": "https://resy.com/",
    "rottentomatoes": "https://www.rottentomatoes.com/",
    "ryanair": "https://www.ryanair.com/",
    "shopping.google": "https://shopping.google.com/",
    "sixflags": "https://www.sixflags.com/",
    "soundcloud": "https://soundcloud.com/",
    "sports.yahoo": "https://sports.yahoo.com/",
    "spothero": "https://spothero.com/",
    "stocktwits": "https://stocktwits.com/",
    "store.steampowered": "https://store.steampowered.com/",
    "stubhub": "https://www.stubhub.com/",
    "student": "https://www.student.com/",
    "target": "https://www.target.com/",
    "tesla": "https://www.tesla.com/",
    "theweathernetwork": "https://www.theweathernetwork.com/",
    "thumbtack": "https://www.thumbtack.com/",
    "ticketcenter": "https://www.ticketcenter.com/",
    "tiktok.music": "https://ads.tiktok.com/business/creativecenter/music/pc/en",
    "travelzoo": "https://www.travelzoo.com/",
    "trip": "https://www.trip.com/",
    "tripadvisor": "https://www.tripadvisor.com/",
    "tvguide": "https://www.tvguide.com/",
    "twitter": "https://twitter.com/",
    "udemy": "https://www.udemy.com/",
    "uhaul": "https://www.uhaul.com/",
    "ultimate-guitar": "https://www.ultimate-guitar.com/",
    "umich.edu": "https://umich.edu/",
    "underarmour": "https://www.underarmour.com/",
    "uniqlo": "https://www.uniqlo.com/us/en/",
    "united": "https://www.united.com/",
    "ups": "https://www.ups.com/",
    "us.megabus": "https://us.megabus.com/",
    "usnews.education": "https://www.usnews.com/education",
    "usps": "https://www.usps.com/",
    "viator": "https://www.viator.com/",
    "weather": "https://weather.com/",
    "webmd": "https://www.webmd.com/",
    "yellowpages": "https://www.yellowpages.com/",
    "yelp": "https://www.yelp.com/",
    "zocdoc": "https://www.zocdoc.com/",
}


def download(raw_dir: Path, splits=SPLITS) -> None:
    snapshot_download(
        REPO_ID, repo_type="dataset", local_dir=raw_dir,
        allow_patterns=[f"data/{split}-*.parquet" for split in splits],
    )


def _element(row: dict) -> dict | None:
    candidates = [json.loads(c) for c in row["pos_candidates"]]
    chosen = next((c for c in candidates if c.get("is_original_target")), None)
    chosen = chosen or (candidates[0] if candidates else None)
    if chosen is None:
        return None
    rect = json.loads(chosen["attributes"]).get("bounding_box_rect")
    return {
        "element_id": int(chosen["backend_node_id"]),
        "bbox": [float(v) for v in rect.split(",")] if rect else None,
        "point": None,
    }


def _ground_truth(row: dict) -> dict:
    operation = json.loads(row["operation"])
    op = operation["original_op"].lower()
    value = operation["value"] or None
    element = _element(row)
    if op == "enter":
        return ground_truth("press_key", element, key="Enter")
    if op == "type":
        return ground_truth("type", element, text=value)
    if op == "select":
        return ground_truth("select", element, option=value)
    return ground_truth(op, element)


def convert(raw_dir: Path, out_dir: Path) -> tuple[int, int]:
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    trajectories: dict[str, dict] = {}
    for parquet_path in sorted((raw_dir / "data").glob("test_*.parquet")):
        split_type = parquet_path.name.split("-")[0]
        logger.info("Reading %s", parquet_path.name)
        for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=16):
            for row in batch.to_pylist():
                convert_row(row, split_type, out_dir, trajectories)
    return write_views(out_dir, list(trajectories.values()))


def convert_row(row: dict, split_type: str, out_dir: Path, trajectories: dict,
                dataset: str = "multimodal-mind2web", split: str = "test") -> dict:
    """Write the step's files, add it to its trajectory and return it."""
    trajectory_id = row["annotation_id"]
    index = int(row["target_action_index"])
    directory = step_dir(out_dir, trajectory_id, index)
    directory.mkdir(parents=True)

    screenshot = None
    if row["screenshot"] is not None:
        image_bytes = row["screenshot"]["bytes"]
        image = Image.open(io.BytesIO(image_bytes))
        screenshot_path = directory / f"screenshot.{image.format.lower()}"
        screenshot_path.write_bytes(image_bytes)
        screenshot = {"path": relative(screenshot_path, out_dir), "width": image.width, "height": image.height}
    html_path = directory / "page.html"
    html_path.write_text(row["raw_html"], encoding="utf-8")

    homepage = HOMEPAGES.get(row["website"])
    if homepage is None:
        logger.warning("No homepage known for website %r", row["website"])
    trajectory = trajectories.setdefault(trajectory_id, {
        "trajectory": trajectory_id,
        "dataset": dataset,
        "split": split,
        "query": row["confirmed_task"],
        "base_website": base_website(homepage) if homepage else row["website"],
        "origin_url": homepage,
        "tags": [row["domain"], row["subdomain"], split_type] + ([INFERRED_ORIGIN_TAG] if homepage else []),
        "steps": [],
    })
    step = {
        "step_index": index,
        "url": None,
        "language": LANGUAGE,
        "ground_truth": _ground_truth(row),
        "screenshot": screenshot,
        "html_path": relative(html_path, out_dir),
        "ax_path": None,
        "dom_path": None,
    }
    trajectory["steps"].append(step)
    return step
