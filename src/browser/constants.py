DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

VIEWPORT = {"width": 1280, "height": 800}

# Computed styles requested in DOMSnapshot.captureSnapshot; the page extractor
# reads the snapshot's styles by this list.
COMPUTED_STYLE_KEYS = ["display", "visibility", "opacity", "cursor", "background-image"]

# Keep cross-origin iframes in the page's process, so the DOM snapshot
# includes their content.
CHROME_ARGS = ["--disable-site-isolation-trials", "--disable-features=IsolateOrigins,site-per-process"]
