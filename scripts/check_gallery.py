"""Verify every gallery image, GIF frame count, local link, and browser layout."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.gallery / "manifest.json").read_text())
    if "animations" in manifest:
        frames = manifest["animations"]
    elif "recordings" in manifest:
        frames = {row["label"]: row["frames"] for row in manifest["recordings"]}
        frames["disect-cylinder-cutting"] = manifest["external_summary"]["motion_frames"]
    else:
        frames = {"recursive-model-drift": manifest["gif_frames"]}
    for name, count in frames.items():
        with Image.open(args.gallery / f"{name}.gif") as gif:
            assert gif.n_frames == count, f"{name}: recorded frame count mismatch"
            for index in range(count):
                gif.seek(index)
                pixels = np.asarray(gif.convert("RGB")).astype(int)
                assert np.count_nonzero(np.ptp(pixels, axis=2) > 60) > 100
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        for name, width, height in [("desktop", 1440, 900), ("narrow", 390, 844)]:
            page = browser.new_page(viewport={"width": width, "height": height})
            errors, requests = [], []
            page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
            page.on(
                "request",
                lambda request, requests=requests: (
                    requests.append(request.url)
                    if request.url.startswith(("http://", "https://"))
                    else None
                ),
            )
            page.goto((args.gallery / "index.html").resolve().as_uri())
            images = page.locator("img")
            for image in images.all():
                image.scroll_into_view_if_needed()
                image.evaluate("image => image.loading = 'eager'")
                image.evaluate("image => image.decode()")
                assert image.evaluate("image => image.naturalWidth > 0 && image.alt.length > 0")
            for link in page.locator("a").all():
                href = link.get_attribute("href")
                if not href.startswith("https://"):
                    assert (args.gallery / href).is_file(), f"Missing gallery link: {href}"
            assert not page.evaluate("document.documentElement.scrollWidth > innerWidth")
            assert not errors and not requests, (errors, requests)
            animation = images.first
            animation.scroll_into_view_if_needed()
            animation.evaluate("image => image.src += '?restart=1'")
            animation.evaluate("image => image.decode()")
            before = Image.open(io.BytesIO(animation.screenshot())).convert("RGB")
            page.wait_for_timeout(400)
            after = Image.open(io.BytesIO(animation.screenshot())).convert("RGB")
            assert ImageChops.difference(before, after).getbbox(), "Browser GIF did not animate"
            page.evaluate("window.scrollTo(0, 0)")
            page.screenshot(path=str(args.output / f"{name}.png"), full_page=True)
            results.append(
                {
                    "viewport": name,
                    "images_loaded_and_labeled": images.count(),
                    "gifs_verified": len(frames),
                    "browser_gif_changed_pixels": True,
                    "local_links_exist": True,
                    "horizontal_overflow": False,
                    "page_errors": errors,
                    "network_requests": requests,
                }
            )
            page.close()
        browser.close()
    (args.output / "checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
