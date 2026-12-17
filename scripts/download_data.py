"""Download the public NHTSA recalls flat file (recalls received since 2010).

About 15 MB zipped / 300 MB unzipped. Saved to data/raw/ (git-ignored).
Source and field spec: https://www.nhtsa.gov/nhtsa-datasets-and-apis
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

URL = "https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip"
DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "FLAT_RCL_POST_2010.zip"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}\n        -> {DEST}")
    try:
        urllib.request.urlretrieve(URL, DEST)
    except Exception as exc:  # noqa: BLE001 - surface any network error plainly
        sys.exit(f"Download failed: {exc}. Check the current file name on the NHTSA datasets page.")
    print(f"Done ({DEST.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
