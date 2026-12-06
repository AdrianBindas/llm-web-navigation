DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

VIEWPORT = {"width": 1280, "height": 800}

# Computed styles requested in DOMSnapshot.captureSnapshot; the page extractor
# reads the snapshot's styles by this list.
COMPUTED_STYLE_KEYS = ["display", "visibility", "opacity", "cursor", "background-image"]

CHROME_ARGS = [
    # Keep cross-origin iframes in the page's process, so the DOM snapshot
    # includes their content.
    "--disable-site-isolation-trials", "--disable-features=IsolateOrigins,site-per-process",
    # A headed window on a scaled display would otherwise report DOM snapshot
    # boxes in screen pixels instead of the CSS pixels of the screenshot.
    "--force-device-scale-factor=1",
]
