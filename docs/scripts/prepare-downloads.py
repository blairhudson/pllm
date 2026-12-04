"""Publish the benchmark report linked by the static site."""

from __future__ import annotations
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    downloads = ROOT / "docs/public/downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    evidence = ROOT / "docs/evidence"
    shutil.copyfile(
        evidence / "current-runtime-2026-09-11.json",
        downloads / "current-runtime-2026-09-11.json",
    )
    for obsolete in ("evidence.zip", "lifecycle-summary.json"):
        (downloads / obsolete).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
