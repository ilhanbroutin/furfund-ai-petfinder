"""End-to-end Playwright verification & screenshot capture for FurFund AI web app."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
SHOTS_DIR = ROOT / "submission" / "screenshots"
TEST_IMG = ROOT / "artifacts" / "samples" / "studio_03.jpg"
PORT = 4173
URL = f"http://localhost:{PORT}/"


def wait_for_server(url: str, timeout: float = 20.0) -> None:
    import urllib.request

    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"Preview server did not start at {url}")


def main() -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        ["npx.cmd", "vite", "preview", "--port", str(PORT), "--strictPort"],
        cwd=str(WEB_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        wait_for_server(URL)
        print(f"[ok] Preview server live at {URL}")

        with sync_playwright() as p:
            # Prefer Playwright's installed chromium-1259 or system Chrome
            exe_candidates = [
                Path.home() / "AppData/Local/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-win64/chrome-headless-shell.exe",
                Path.home() / "AppData/Local/ms-playwright/chromium-1259/chrome-win/chrome.exe",
                Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            ]
            exe_path = next((str(x) for x in exe_candidates if x.exists()), None)
            browser = p.chromium.launch(headless=True, executable_path=exe_path) if exe_path else p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(URL, wait_until="networkidle", timeout=30000)

            # 1. Wait for initial ONNX score in FurBoost Studio
            page.wait_for_function(
                """() => {
                    const el = document.querySelector('[data-testid="pawpularity-score"]');
                    return el && /^\\d+(\\.\\d+)?$/.test(el.textContent.trim());
                }""",
                timeout=45000,
            )
            init_score = page.locator('[data-testid="pawpularity-score"]').inner_text().strip()
            print(f"[studio] Initial ONNX score = {init_score}")

            # Upload a fresh local image file
            if TEST_IMG.exists():
                page.set_input_files('input[type="file"]', str(TEST_IMG))
                page.wait_for_timeout(1200)
                page.wait_for_function(
                    """() => {
                        const el = document.querySelector('[data-testid="pawpularity-score"]');
                        return el && /^\\d+(\\.\\d+)?$/.test(el.textContent.trim());
                    }""",
                    timeout=30000,
                )
                upload_score = page.locator('[data-testid="pawpularity-score"]').inner_text().strip()
                print(f"[studio] Uploaded fresh image ONNX score = {upload_score}")

            # Run 6-candidate AI Auto-Crop & Enhance
            page.click('[data-testid="btn-auto-crop"]')
            page.wait_for_selector('[data-testid="autocrop-result"]', timeout=45000)
            after_score = page.locator('[data-testid="pawpularity-score"]').inner_text().strip()
            print(f"[studio] After 6-candidate auto-crop ONNX score = {after_score}")
            page.wait_for_timeout(400)
            page.screenshot(path=str(SHOTS_DIR / "01_furboost_studio.png"), full_page=True)

            # Test Simulated Checkout modal -> unlock HD card
            page.click('[data-testid="btn-unlock-card"]')
            page.wait_for_timeout(300)
            page.screenshot(path=str(SHOTS_DIR / "05_simulated_checkout.png"))
            page.get_by_role("button", name="Confirm Simulated Pledge").click()
            page.wait_for_timeout(900)
            page.get_by_role("button", name="Return to App").click()
            page.wait_for_selector('[data-testid="btn-download-hd"]', timeout=5000)
            print("[studio] Simulated checkout unlocked HD card download!")

            # 2. Switch to Urgent Rescue Radar & verify live profile updates
            page.click('[data-testid="tab-radar"]')
            page.wait_for_selector('[data-testid="live-urgency-pct"]', timeout=10000)
            u_before = page.locator('[data-testid="live-urgency-pct"]').inner_text().strip()
            g_before = page.locator('[data-testid="live-care-goal"]').inner_text().strip()

            page.fill('[data-testid="input-pet-age"]', "84")
            page.select_option('[data-testid="select-pet-health"]', "3")
            page.select_option('[data-testid="select-pet-vaccinated"]', "2")
            page.wait_for_timeout(300)
            u_after = page.locator('[data-testid="live-urgency-pct"]').inner_text().strip()
            g_after = page.locator('[data-testid="live-care-goal"]').inner_text().strip()
            print(f"[radar] Urgency: {u_before} -> {u_after} | Care Goal: {g_before} -> {g_after}")
            assert g_before != g_after, "Expected care goal to change for senior injured pet!"
            page.screenshot(path=str(SHOTS_DIR / "02_urgent_rescue_radar.png"), full_page=True)

            # 3. Switch to Anti-Abuse Guard & test presets
            page.click('[data-testid="tab-guard"]')
            page.wait_for_selector('[data-testid="abuse-decision"]', timeout=10000)
            d_legit = page.locator('[data-testid="abuse-decision"]').inner_text().strip()
            page.click('[data-testid="preset-viral_spike"]')
            page.wait_for_timeout(200)
            d_viral = page.locator('[data-testid="abuse-decision"]').inner_text().strip()
            page.click('[data-testid="preset-click_farm"]')
            page.wait_for_timeout(200)
            d_bot = page.locator('[data-testid="abuse-decision"]').inner_text().strip()
            print(f"[guard] Decisions: Genuine={d_legit}, ViralSpike={d_viral}, ClickFarm={d_bot}")
            assert d_legit == "ALLOW", f"Expected ALLOW for genuine donor, got {d_legit}"
            assert d_bot == "BLOCK", f"Expected BLOCK for click farm, got {d_bot}"
            page.screenshot(path=str(SHOTS_DIR / "03_anti_abuse_guard.png"), full_page=True)

            # 4. Switch to Validation & Unit Economics
            page.click('[data-testid="tab-metrics"]')
            page.wait_for_timeout(400)
            page.screenshot(path=str(SHOTS_DIR / "04_validation_economics.png"), full_page=True)
            print("[metrics] Validation & Unit Economics screenshot saved")

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    if page_errors or console_errors:
        print(f"[warn] page_errors={page_errors}")
        print(f"[warn] console_errors={console_errors}")
        if page_errors:
            sys.exit(1)
    else:
        print("[ok] E2E verification PASSED with zero console errors and zero page errors!")


if __name__ == "__main__":
    main()
