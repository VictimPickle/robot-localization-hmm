"""Render the two panels used in the README from the actual replay canvas."""

from pathlib import Path

from playwright.sync_api import sync_playwright


def figure(page):
    page.goto(Path("docs/index.html").resolve().as_uri())
    panels = []
    for mode in ("filter", "smooth"):
        page.click("#" + mode)
        panels.append(page.locator("#board").evaluate("canvas => canvas.toDataURL()"))
    page.set_content("""
    <!doctype html>
    <style>
      body { margin: 0; background: #f5f2e9; color: #242621; display: flex;
             padding: 28px 34px 32px 18px; gap: 42px }
      section { flex: 1 }
      h2 { font: 32px Georgia; margin: 0 0 7px 4% }
      p { font: 20px 'Segoe UI', sans-serif; margin: 0 0 20px 4%; color: #763c21 }
      img { display: block; width: 100% }
    </style>
    <section><h2>Filtering</h2><p>Readings through step 36</p><img></section>
    <section><h2>Smoothing</h2><p>All 80 readings, same step</p><img></section>
    """)
    for image, panel in zip(page.locator("img").all(), panels):
        image.evaluate("(img, url) => { img.src = url; return img.decode(); }", panel)
    page.screenshot(path="docs/step-36.png", full_page=True)


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        figure(browser.new_page(viewport={"width": 1080, "height": 400}))
        browser.close()
