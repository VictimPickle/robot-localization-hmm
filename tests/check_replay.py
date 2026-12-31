"""Optional browser test. Run after building output/replay.html."""

import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check(page):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(Path("output/replay.html").resolve().as_uri())
    expect(page.locator("#board")).to_be_visible()
    expect(page.locator("#counter")).to_have_text("Step 36 / 80")
    expect(page.locator("#estimate")).to_have_text("(3, 1)")
    page.screenshot(path="output/desktop.png", full_page=True)
    page.click("#smooth")
    expect(page.locator("#estimate")).to_have_text("(4, 0)")
    page.select_option("#mode", "none")
    expect(page.locator("#wall")).to_have_text("Hidden")
    expect(page.locator("#beacon")).to_have_text("Hidden")
    page.click("#next")
    expect(page.locator("#counter")).to_have_text("Step 37 / 80")
    page.click("#previous")
    page.select_option("#mode", "both")
    page.click("#filter")
    for width in (320, 390, 768, 1024):
        page.set_viewport_size({"width": width, "height": 850})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if width == 390:
            page.screenshot(path="output/mobile.png", full_page=True)
    page.locator("#step").press("End")
    expect(page.locator("#next")).to_be_disabled()
    page.click("#play")
    expect(page.locator("#counter")).to_have_text("Step 1 / 80")
    page.click("#play")
    page.locator("#step").press("Home")
    expect(page.locator("#previous")).to_be_disabled()
    with page.expect_download() as downloaded:
        page.click("#download")
    trace = json.loads(downloaded.value.path().read_text())
    assert len(trace["truth"]) == 81 and len(trace["actions"]) == 80
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        check(browser.new_page(viewport={"width": 1250, "height": 900}))
        browser.close()
