# Source code documentation

## Utils
### Snapshot Archiver (`util/snapshot_archiver`)
A small CLI that attaches to an **already-running Chrome** over the DevTools
Protocol and archives the current page into an organized, domain-grouped corpus
used to test the navigation project. Each capture saves four artifacts and
appends a record to `data/snapshots.json`.

Usage:

1. Launch Chrome with remote debugging enabled (once):
   - Windows: `chrome.exe --remote-debugging-port=9222`
   - macOS: `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --remote-debugging-port=9222`
   - Linux: `google-chrome --remote-debugging-port=9222`
2. Navigate to the page you want to snapshot, then run:

```bash
python snapshot_archiver_demo.py                 # capture the active tab
python snapshot_archiver_demo.py --tab google    # tab whose URL contains "google"
python snapshot_archiver_demo.py --tab 0         # first tab by index
python snapshot_archiver_demo.py --full-page     # full-length screenshot
python snapshot_archiver_demo.py --list          # print the index grouped by domain
```

Attaching never closes your Chrome or its tabs — it only disconnects on exit.

Layout produced:

```
data/
  snapshots.json                         # index, keyed by domain
  snapshots/
    google.com/
      search_20261027-170215/
        screenshot.png                   # PNG of the current viewport (or full page)
        page.html                        # live, rendered HTML (page.content())
        dom_snapshot.json                # CDP DOMSnapshot.captureSnapshot
        metadata.json                    # final URL, title, viewport, user-agent, timestamp
```

Snapshots of the same domain (e.g. `google.com/search`, `google.com/ai`) are
grouped under one domain key. The DOM snapshot matches the shape consumed by
`page_extractor.SnapshotParser`, so an archived page can be replayed through the
existing extraction pipeline.
