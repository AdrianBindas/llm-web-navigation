"""Import Multimodal-Mind2Web (osunlp/Multimodal-Mind2Web).

Each source row is one step: raw HTML, a full-page screenshot, the operation
and the ground-truth element (``pos_candidates``). Steps are grouped into
trajectories by ``annotation_id``. Every element in the HTML carries a
``backend_node_id``, which is used as the element id.

The dataset has no step instruction, so steps are multi-step only. It records
no URLs: the first step's ``step_origin_url`` is inferred from the website name
(and tagged as such), later ones stay unknown.

Trajectories in the converted Aguvis multi-step file are left out: Aguvis has
the same steps with a step instruction and chain of thought. Convert Aguvis
first (``convert all`` does).
"""

from __future__ import annotations

import io
import json
import logging
import shutil
from pathlib import Path

import polars as pl
from huggingface_hub import snapshot_download
from PIL import Image

from .common import INFERRED_ORIGIN_TAG, base_website, relative, step_dir, steps_frame

logger = logging.getLogger(__name__)

REPO_ID = "osunlp/Multimodal-Mind2Web"
SPLITS = ("train", "test_task", "test_website", "test_domain")
ELEMENT_ATTRIBUTE = "backend_node_id"
ORIGIN_COLUMN = "action_uid"
LANGUAGE = "en"
BATCH_ROWS = 64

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


def patterns(full: bool, splits=SPLITS) -> list[str]:
    """Shard files of the given splits; the demo takes the first shard of each."""
    shard = "*" if full else "00000"
    return [f"data/{split}-{shard}-*.parquet" for split in splits]


def download(raw_dir: Path, full: bool = False, splits=SPLITS) -> None:
    snapshot_download(REPO_ID, repo_type="dataset", local_dir=raw_dir, allow_patterns=patterns(full, splits))


def load(raw_dir: Path, full: bool = False, splits=SPLITS) -> pl.LazyFrame:
    """Raw rows of the downloaded shards, with their ``split``."""
    frames = [pl.scan_parquet(path).with_columns(split=pl.lit(path.name.split("-")[0]))
              for pattern in patterns(full, splits) for path in sorted(raw_dir.glob(pattern))]
    if not frames:
        raise FileNotFoundError(f"no Mind2Web shards in {raw_dir}; download them first")
    return pl.concat(frames)


def _element(row: dict) -> dict:
    candidates = [json.loads(c) for c in row["pos_candidates"]]
    chosen = next((c for c in candidates if c.get("is_original_target")), None)
    chosen = chosen or (candidates[0] if candidates else None)
    if chosen is None:
        return {}
    rect = json.loads(chosen["attributes"]).get("bounding_box_rect")
    return {
        "gt_html_element": str(chosen["backend_node_id"]),
        "gt_bbox": [float(v) for v in rect.split(",")] if rect else None,
    }


def _ground_truth(row: dict) -> dict:
    operation = json.loads(row["operation"])
    op = operation["original_op"].lower()
    value = operation["value"] or None
    truth = _element(row)
    if op == "enter":
        return {**truth, "gt_action_type": "press_key", "gt_key": "Enter"}
    if op == "type":
        return {**truth, "gt_action_type": "type", "gt_text": value}
    if op == "select":
        return {**truth, "gt_action_type": "select", "gt_text": value}
    return {**truth, "gt_action_type": op}


def step(row: dict, out_dir: Path, dataset: str = "mind2web") -> dict:
    """Write the step's files and return its step row."""
    trajectory = row["annotation_id"]
    index = int(row["target_action_index"])
    directory = step_dir(out_dir, trajectory, index)
    directory.mkdir(parents=True)

    screenshot = {}
    if row["screenshot"] is not None:
        image_bytes = row["screenshot"]["bytes"]
        image = Image.open(io.BytesIO(image_bytes))
        path = directory / f"screenshot.{image.format.lower()}"
        path.write_bytes(image_bytes)
        screenshot = {"screenshot_path": relative(path, out_dir), "width": image.width, "height": image.height}
    html_path = directory / "page.html"
    html_path.write_text(row["raw_html"], encoding="utf-8")

    homepage = HOMEPAGES.get(row["website"])
    if homepage is None:
        logger.debug("No homepage known for website %r", row["website"])
    return {
        "trajectory": trajectory,
        "origin_id": row["action_uid"],
        "step_index": index,
        "dataset": dataset,
        "split": row["split"],
        "trajectory_query": row["confirmed_task"],
        "base_website": base_website(homepage) if homepage else row["website"],
        "step_origin_url": homepage if index == 0 else None,
        "language": LANGUAGE,
        "tags": [row["domain"], row["subdomain"]] + ([INFERRED_ORIGIN_TAG] if homepage else []),
        **_ground_truth(row),
        **screenshot,
        "html_path": relative(html_path, out_dir),
    }


def aguvis_trajectories(datasets_dir: Path) -> list[str]:
    """Trajectories Aguvis keeps whole (its multi-step file), or none if Aguvis is not converted."""
    path = datasets_dir / "aguvis" / "multi_step.parquet"
    if not path.exists():
        logger.warning("Aguvis is not converted, so no Mind2Web steps are left out as duplicates.")
        return []
    return pl.read_parquet(path, columns=["trajectory"])["trajectory"].unique().to_list()


def convert(raw_dir: Path, out_dir: Path, full: bool = False) -> pl.DataFrame:
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    logger.warning("Mind2Web leaves out the trajectories in the converted Aguvis output; "
                   "convert Aguvis first or the result depends on its last conversion.")
    in_aguvis = pl.col("annotation_id").is_in(aguvis_trajectories(out_dir.parent))
    skipped = load(raw_dir, full).filter(in_aguvis).select(pl.len(), pl.col("annotation_id").n_unique()).collect()
    logger.info("Left out %d steps in %d trajectories that Aguvis has.", *skipped.row(0))
    rows = []
    for batch in load(raw_dir, full).filter(~in_aguvis).collect_batches(chunk_size=BATCH_ROWS):
        rows.extend(step(row, out_dir) for row in batch.iter_rows(named=True))
    return steps_frame(rows)
