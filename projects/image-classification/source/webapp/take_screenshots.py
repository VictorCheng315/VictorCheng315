"""Start the Streamlit app, drive it with a headless browser and save screenshots to screenshots/.

Usage: python take_screenshots.py IMAGE [IMAGE ...] COMPARE_IMAGE
Needs `pip install playwright`. Uses the installed Microsoft Edge (channel="msedge"), so no browser download is needed.
Each IMAGE is uploaded with a different model selected; COMPARE_IMAGE is shown with "compare all models" ticked.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
OUT = HERE / "screenshots"
PORT = 8599
MODELS = [m["name"] for m in json.loads((HERE / "models" / "models.json").read_text())["models"]]


def wait_for_server(url, timeout=60):
    for _ in range(timeout * 2):
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Streamlit did not start")


def select_model(page, name):
    page.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').first.click()
    page.get_by_role("option", name=name, exact=True).click()
    page.wait_for_timeout(1200)


def wait_done(page):
    page.wait_for_timeout(800)
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=60000)
    page.wait_for_timeout(800)


def main(images, compare_image):
    OUT.mkdir(exist_ok=True)
    server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(HERE / "app.py"), "--server.port", str(PORT),
                               "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=HERE)
    try:
        wait_for_server(f"http://localhost:{PORT}")
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1500, "height": 1250})
            page.goto(f"http://localhost:{PORT}")
            page.wait_for_selector('[data-testid="stFileUploader"]', timeout=60000)
            page.wait_for_timeout(1500)
            page.screenshot(path=str(OUT / "01_home.png"), full_page=True)

            # open the dropdown to show the model choices
            page.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').first.click()
            page.wait_for_timeout(600)
            page.screenshot(path=str(OUT / "02_model_dropdown.png"), full_page=True)
            page.keyboard.press("Escape")

            for k, img in enumerate(images):
                model = MODELS[k % len(MODELS)]
                select_model(page, model)
                page.locator('[data-testid="stFileUploader"] input[type="file"]').set_input_files(str(img))
                wait_done(page)
                page.screenshot(path=str(OUT / f"{k + 3:02d}_prediction_{model.split(' (')[0].replace(' ', '_')}.png"),
                                full_page=True)
                page.locator('[data-testid="stFileUploaderDeleteBtn"] button').first.click()   # clear the upload
                wait_done(page)

            # compare all models on the first image
            page.locator('[data-testid="stSidebar"] [data-testid="stCheckbox"] label').first.click()
            page.locator('[data-testid="stFileUploader"] input[type="file"]').set_input_files(str(compare_image))
            wait_done(page)
            page.screenshot(path=str(OUT / f"{len(images) + 3:02d}_compare_all_models.png"), full_page=True)
            browser.close()
    finally:
        server.terminate()
    print("saved:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:-1]], Path(sys.argv[-1]))
