"""Check offline replay rendering and animation in desktop and narrow viewports."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "checks.json").unlink(missing_ok=True)
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            headless=True,
            args=[
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
            ],
        )
        for name, width, height in [("desktop", 1440, 900), ("narrow", 390, 844)]:
            page = browser.new_page(viewport={"width": width, "height": height})
            errors = []
            network_requests = []
            page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
            page.on(
                "request",
                lambda request, requests=network_requests: (
                    requests.append(request.url)
                    if request.url.startswith(("http://", "https://"))
                    else None
                ),
            )
            page.goto(args.html.resolve().as_uri())
            page.wait_for_function("document.querySelector('.js-plotly-plot')?._fullLayout?.scene")
            page.wait_for_function(
                "document.querySelector('.js-plotly-plot')?._transitionData?._frames?.length > 1"
            )
            page.wait_for_function("document.querySelector('.js-plotly-plot')?.dataset.framed")
            canvas = page.locator(".gl-container canvas").first
            canvas.wait_for(state="visible")
            page.wait_for_timeout(1000)
            before = Image.open(io.BytesIO(canvas.screenshot())).convert("RGB")
            pixels = np.asarray(before).astype(int)
            colored = int(np.count_nonzero(pixels.max(axis=2) - pixels.min(axis=2) > 60))
            assert colored > 100, f"{name}: missing colored simulation geometry"
            page.screenshot(path=str(args.output / f"{name}-initial.png"), full_page=True)
            page.get_by_text("Play", exact=True).click()
            page.wait_for_function(
                "document.querySelector('.js-plotly-plot')._fullLayout.sliders[0].active > 0"
            )
            page.get_by_text("Pause", exact=True).click()
            page.evaluate("""async () => {
                const plot = document.querySelector('.js-plotly-plot');
                const last = plot._transitionData._frames.at(-1).name;
                await Plotly.animate(plot, [last], {
                    mode: 'immediate', transition: {duration: 0},
                    frame: {duration: 0, redraw: true}
                });
            }""")
            page.wait_for_timeout(500)
            after = Image.open(io.BytesIO(canvas.screenshot())).convert("RGB")
            assert ImageChops.difference(before, after).getbbox(), f"{name}: scene did not change"
            for frame in (before, after):
                pixels = np.asarray(frame).astype(int)
                mask = pixels.max(axis=2) - pixels.min(axis=2) > 60
                y, x = np.where(mask)
                assert len(x) > 100, f"{name}: missing geometry in a replay frame"
                assert min(x) > 5 and max(x) < frame.width - 6, f"{name}: cropped horizontally"
                assert min(y) > 5 and max(y) < frame.height - 6, f"{name}: cropped vertically"
            assert not errors, errors
            assert not network_requests, network_requests
            overflow = page.evaluate("document.documentElement.scrollWidth > innerWidth")
            assert not overflow, f"{name}: horizontal page overflow"
            page.screenshot(path=str(args.output / f"{name}-final.png"), full_page=True)
            results.append(
                {
                    "viewport": name,
                    "width": width,
                    "height": height,
                    "colored_canvas_pixels": colored,
                    "animation_changed_pixels": True,
                    "play_pause_clicked": True,
                    "geometry_in_frame": True,
                    "page_errors": errors,
                    "network_requests": network_requests,
                    "horizontal_overflow": overflow,
                }
            )
            page.close()
        browser.close()
    (args.output / "checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
