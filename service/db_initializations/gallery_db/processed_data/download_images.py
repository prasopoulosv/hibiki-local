#!/usr/bin/env python3

import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup


BASE_DIR = Path.cwd()
JSON_PATH = BASE_DIR / "images.json"
OUTPUT_DIR = BASE_DIR / "images"

TIMEOUT = 60
SLEEP_BETWEEN_REQUESTS = 0.5

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/150.0 Safari/537.36"
    )
}

session = requests.Session()
session.headers.update(HEADERS)


def extract_url(reference: str) -> str:
    urls = re.findall(r"https?://[^\s]+", reference or "")
    if not urls:
        raise ValueError(f"No URL found in reference: {reference!r}")
    return urls[-1].rstrip(".,);]")


def fetch_html(page_url: str):
    response = session.get(page_url, timeout=TIMEOUT)
    response.raise_for_status()
    return response, BeautifulSoup(response.text, "html.parser")


def resolve_densho(page_url: str) -> str:
    response, soup = fetch_html(page_url)

    # Prefer a reasonably sized archival derivative over the huge master file.
    for label in ("download large", "download full-size"):
        for link in soup.find_all("a", href=True):
            text = " ".join(link.stripped_strings).lower()
            if label in text:
                return urljoin(page_url, link["href"])

    for attrs in ({"property": "og:image"}, {"name": "twitter:image"}):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            return urljoin(page_url, tag["content"])

    raise RuntimeError(f"Could not locate downloadable image on Densho page: {page_url}")


def resolve_calstate(page_url: str) -> str:
    response, soup = fetch_html(page_url)

    for attrs in ({"property": "og:image"}, {"name": "twitter:image"}):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            return urljoin(page_url, tag["content"])

    preferred_words = (
        "download",
        "original",
        "full size",
        "full-size",
        "full resolution",
    )

    for link in soup.find_all("a", href=True):
        text = " ".join(link.stripped_strings).lower()
        href = link["href"]
        if any(word in text for word in preferred_words):
            if any(
                token in href.lower()
                for token in (
                    ".jpg", ".jpeg", ".png", ".tif", ".tiff",
                    "/downloads/", "/download/", "/file/", "/iiif/",
                )
            ):
                return urljoin(page_url, href)

    iiif_matches = re.findall(
        r'https?://[^"\']+/iiif/[^"\']+',
        response.text,
        flags=re.IGNORECASE,
    )
    if iiif_matches:
        return iiif_matches[0].replace("&amp;", "&")

    candidates = []
    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src")
        if not src:
            continue

        width = img.get("width")
        try:
            width = int(width)
        except (TypeError, ValueError):
            width = 0

        candidates.append((width, urljoin(page_url, src)))

    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]

    raise RuntimeError(
        f"Could not locate image URL on Cal State archive page: {page_url}"
    )


def resolve_image_url(page_url: str) -> str:
    hostname = (urlparse(page_url).hostname or "").lower()

    if "ddr.densho.org" in hostname:
        return resolve_densho(page_url)

    if "archives.calstate.edu" in hostname:
        return resolve_calstate(page_url)

    response = session.get(page_url, timeout=TIMEOUT)
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()
    if content_type.startswith("image/"):
        return page_url

    soup = BeautifulSoup(response.text, "html.parser")
    for attrs in ({"property": "og:image"}, {"name": "twitter:image"}):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            return urljoin(page_url, tag["content"])

    raise RuntimeError(f"Unsupported source page: {page_url}")


def download_image(image_url: str, destination: Path) -> None:
    with session.get(image_url, stream=True, timeout=TIMEOUT) as response:
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "").lower()
        if not content_type.startswith("image/") and "octet-stream" not in content_type:
            raise RuntimeError(
                f"Expected image but received {content_type!r} from {image_url}"
            )

        destination.parent.mkdir(parents=True, exist_ok=True)

        temp_path = destination.with_name(destination.name + ".part")
        try:
            with temp_path.open("wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            temp_path.replace(destination)
        finally:
            if temp_path.exists():
                temp_path.unlink()


def main():
    if not JSON_PATH.exists():
        print(f"ERROR: expected {JSON_PATH}", file=sys.stderr)
        print(
            'Rename your copied file from "images (1).json" to "images.json" '
            "and place it beside populate_images.sh.",
            file=sys.stderr,
        )
        return 1

    try:
        with JSON_PATH.open("r", encoding="utf-8") as f:
            records = json.load(f)
    except Exception as exc:
        print(f"ERROR: could not read {JSON_PATH}: {exc}", file=sys.stderr)
        return 1

    if not isinstance(records, list):
        print("ERROR: images.json must contain a top-level JSON array.", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total = len(records)
    successes = 0
    failures = []

    for index, record in enumerate(records, start=1):
        filename = str(record.get("image_source", "")).strip()
        reference = str(record.get("reference", "")).strip()

        if not filename or not reference:
            print(f"[{index}/{total}] SKIP    missing image_source/reference")
            failures.append({
                "image_source": filename,
                "reference": reference,
                "error": "missing image_source or reference",
            })
            continue

        # Prevent a malformed filename from escaping ./images.
        destination = OUTPUT_DIR / Path(filename).name

        if destination.exists() and destination.stat().st_size > 0:
            print(f"[{index}/{total}] EXISTS  {destination.name}")
            successes += 1
            continue

        try:
            page_url = extract_url(reference)
            print(f"[{index}/{total}] RESOLVE {destination.name}")
            image_url = resolve_image_url(page_url)
            print(f"[{index}/{total}] GET     {image_url}")
            download_image(image_url, destination)

            size_mb = destination.stat().st_size / (1024 * 1024)
            print(f"[{index}/{total}] SAVED   {destination.name} ({size_mb:.2f} MB)")
            successes += 1

        except Exception as exc:
            print(f"[{index}/{total}] FAILED  {destination.name}: {exc}")
            failures.append({
                "image_source": destination.name,
                "reference": reference,
                "error": str(exc),
            })

        time.sleep(SLEEP_BETWEEN_REQUESTS)

    print()
    print(f"Resolved: {successes}/{total}")

    failure_path = BASE_DIR / "image_download_failures.json"
    if failures:
        failure_path.write_text(
            json.dumps(failures, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Failures: {len(failures)}")
        print(f"Failure log: {failure_path}")
        return 2
    else:
        if failure_path.exists():
            failure_path.unlink()
        print("No failures.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
