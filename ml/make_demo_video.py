"""Produce a crisp, YouTube-ready 1280x720 H.264/AAC MP4 walkthrough (< 3:00) for FurFund.

Records the LIVE deployed GitHub Pages app using crisp timed frames (no blurry WebM,
exact wall-clock sync via ffmpeg concat demuxer), generates voiceover narration via
edge-tts (with Windows SAPI WAV fallback), and renders:
  submission/furfund_demo_video.mp4
"""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = ROOT / "submission" / "video_tmp"
FRAMES_DIR = TMP_DIR / "frames"
OUT_MP4 = ROOT / "submission" / "furfund_demo_video.mp4"
TEST_IMG = ROOT / "artifacts" / "samples" / "studio_03.jpg"
LIVE_URL = "https://ilhanbroutin.github.io/furfund-ai-petfinder/"
KAGGLE_NB_URL = "https://www.kaggle.com/code/ilhanbroutin/furfund-ai-zero-server-pet-fundraising-ml-system"

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
CHROME_CANDIDATES = [
    Path.home() / "AppData/Local/ms-playwright/chromium-1259/chrome-win/chrome.exe",
    Path.home() / "AppData/Local/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-win64/chrome-headless-shell.exe",
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]

SCENES = [
    {
        "id": "01_hook",
        "text": (
            "A lonely Donate Now button rarely moves people to give, and cloud AI tools often cost shelters more than they raise. "
            "Meet FurFund, live on GitHub Pages for PetFinder.my. "
            "All three machine learning models run directly inside your browser at zero server inference cost."
        ),
    },
    {
        "id": "02_studio_crop",
        "text": (
            "Here is the photo studio. We upload a fresh pet photo, and our fifteen point three megabyte EfficientNet-B0 ONNX model "
            "scores it locally on the user's CPU. It improves five-fold RMSE from twenty point five nine down to eighteen point five six. "
            "One click on Find best crop tests six frames live and keeps the strongest crop alongside twelve composition diagnostics."
        ),
    },
    {
        "id": "03_card_checkout",
        "text": (
            "Pet owners name their print card and unlock a clean ten-eighty by thirteen-fifty supporter edition paired directly with a high-risk shelter animal. "
            "This checkout runs in sandbox mode with DuitNow QR, FPX, or card options so judges can test the full unlock flow without any real charge."
        ),
    },
    {
        "id": "04_radar_embed",
        "text": (
            "Next, Rescue radar helps shelters prioritize pets most likely to wait over one hundred days. "
            "When we enter an injured, unvaccinated senior dog, our RescuerID-grouped LightGBM model updates long-stay risk to sixty-seven percent "
            "and calculates an itemized care goal of sixteen hundred fifty-three ringgit. "
            "Below, shelters preview a two-line embeddable widget built strictly on starter data with zero live scraping."
        ),
    },
    {
        "id": "05_guard",
        "text": (
            "To keep corporate matching pools safe, Sponsor guard scores session telemetry right in the browser. "
            "Genuine donors are allowed. Viral creator spikes are also allowed instead of falsely blocked. "
            "When we switch to a headless click farm, the model immediately blocks it, achieving zero point eight nine three PR-AUC "
            "and saving over five hundred forty dollars per ten thousand matched actions."
        ),
    },
    {
        "id": "06_metrics_close",
        "text": (
            "Finally, Model and costs surfaces every benchmark from our reproducible Kaggle notebook. "
            "With static hosting and browser inference, operating cost stays around twenty cents per thousand monthly active users, "
            "compared with one hundred twenty dollars for commercial vision API chains, keeping over ninety-eight percent net for animal care. "
            "FurFund is MIT-licensed and ready for PetFinder.my today. Thank you."
        ),
    },
]

CURSOR_INIT_JS = r"""
(() => {
  const addCursor = () => {
    if (document.getElementById('__demo_cursor')) return;
    const dot = document.createElement('div');
    dot.id = '__demo_cursor';
    dot.style.cssText = 'position:fixed;z-index:999999;width:18px;height:18px;border-radius:50%;border:2.5px solid #1B4FD8;background:rgba(27,79,216,0.18);pointer-events:none;transform:translate(-50%,-50%);transition:left 0.14s ease-out,top 0.14s ease-out;left:640px;top:360px;';
    document.body.appendChild(dot);
    document.addEventListener('mousemove', e => {
      dot.style.left = e.clientX + 'px';
      dot.style.top = e.clientY + 'px';
    }, true);
    document.addEventListener('mousedown', e => {
      const r = document.createElement('div');
      r.style.cssText = 'position:fixed;z-index:999998;width:16px;height:16px;border-radius:50%;border:2.5px solid #D97706;pointer-events:none;transform:translate(-50%,-50%) scale(1);opacity:0.95;transition:transform 0.45s ease-out,opacity 0.45s ease-out;left:' + e.clientX + 'px;top:' + e.clientY + 'px;';
      document.body.appendChild(r);
      requestAnimationFrame(() => {
        r.style.transform = 'translate(-50%,-50%) scale(3.2)';
        r.style.opacity = '0';
      });
      setTimeout(() => r.remove(), 480);
    }, true);
  };
  if (document.body) addCursor();
  else window.addEventListener('DOMContentLoaded', addCursor);
})();
"""


async def synth_edge_tts(text: str, out_mp3: Path) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text, voice="en-US-AriaNeural", rate="+5%")
    await comm.save(str(out_mp3))


def synth_sapi_fallback(text: str, out_audio: Path) -> Path:
    wav_path = out_audio.with_suffix(".wav")
    escaped = text.replace("'", "''")
    ps = (
        f"Add-Type -AssemblyName System.Speech; "
        f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.Rate = 1; "
        f"$s.SetOutputToWaveFile('{wav_path}'); "
        f"$s.Speak('{escaped}'); "
        f"$s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    return wav_path


def get_audio_duration(path: Path) -> float:
    proc = subprocess.run([FFMPEG_EXE, "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        raise RuntimeError(f"Could not read duration for {path}:\n{proc.stderr[-300:]}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def generate_voiceovers() -> list[tuple[str, Path, float]]:
    results = []
    use_edge = True
    for sc in SCENES:
        out_audio = TMP_DIR / f"vo_{sc['id']}.mp3"
        if use_edge:
            try:
                asyncio.run(synth_edge_tts(sc["text"], out_audio))
            except Exception as e:
                print(f"[tts] edge-tts unavailable ({str(e)[:120]}); using Windows SAPI", flush=True)
                use_edge = False
                out_audio = synth_sapi_fallback(sc["text"], out_audio)
        else:
            out_audio = synth_sapi_fallback(sc["text"], out_audio)
        dur = get_audio_duration(out_audio)
        print(f"  [vo] {sc['id']}: {dur:.2f}s ({out_audio.stat().st_size / 1024:.0f} KB)", flush=True)
        results.append((sc["id"], out_audio, dur))
    total = sum(x[2] for x in results) + 0.55 * len(results)
    print(f"[vo] Total video length: {total:.1f}s ({total / 60:.2f} min)", flush=True)
    assert total <= 176.0, f"Voiceover exceeds 3:00 cap: {total:.1f}s"
    return results


class FrameRecorder:
    """Captures crisp 1280x720 JPEG screenshots with exact wall-clock durations."""

    def __init__(self, page, out_dir: Path, target_fps: float = 8.0) -> None:
        self.page = page
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.interval = 1.0 / target_fps
        self.frames: list[tuple[Path, float]] = []
        self.counter = 0

    def snap(self) -> None:
        self.counter += 1
        fp = self.out_dir / f"f_{self.counter:05d}.jpg"
        self.page.screenshot(path=str(fp), type="jpeg", quality=88)
        self.frames.append((fp, time.time()))

    def wait_recording(self, target_wall: float) -> None:
        while True:
            self.snap()
            rem = target_wall - time.time()
            if rem <= 0.02:
                break
            time.sleep(min(self.interval, rem))

    def move_and_click(self, locator, pause_after: float = 0.25) -> None:
        try:
            locator.scroll_into_view_if_needed(timeout=4000)
            box = locator.bounding_box(timeout=4000)
            if box:
                self.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=6)
                self.snap()
        except Exception:
            pass
        locator.click()
        self.snap()
        if pause_after > 0:
            self.wait_recording(time.time() + pause_after)

    def smooth_scroll(self, y: int, steps: int = 8) -> None:
        cur = self.page.evaluate("() => window.scrollY")
        for i in range(1, steps + 1):
            t = i / steps
            e = t * t * (3 - 2 * t)
            self.page.evaluate(f"() => window.scrollTo(0, {int(cur + (y - cur) * e)})")
            self.snap()
            time.sleep(0.05)

    def write_scene_mp4(self, start_idx: int, mp3_path: Path, seg_dur: float, out_mp4: Path) -> None:
        scene_frames = self.frames[start_idx:]
        assert scene_frames, f"No frames captured for {out_mp4.name}"
        concat_file = out_mp4.with_suffix(".txt")
        lines = []
        t0 = scene_frames[0][1]
        for i, (fp, ts) in enumerate(scene_frames):
            if i + 1 < len(scene_frames):
                d = max(0.04, scene_frames[i + 1][1] - ts)
            else:
                elapsed = ts - t0
                d = max(0.25, seg_dur - elapsed + 0.3)
            lines.append(f"file '{fp.resolve().as_posix()}'")
            lines.append(f"duration {d:.4f}")
        # ffmpeg concat demuxer needs last file repeated once without duration
        lines.append(f"file '{scene_frames[-1][0].resolve().as_posix()}'")
        concat_file.write_text("\n".join(lines), encoding="utf-8")

        cmd = [
            FFMPEG_EXE, "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-i", str(mp3_path),
            "-filter_complex",
            f"[0:v]scale=1280:720,fps=30,format=yuv420p[v];[1:a]apad=pad_dur=0.8,atrim=0:{seg_dur:.3f},aresample=44100[a]",
            "-map", "[v]",
            "-map", "[a]",
            "-t", f"{seg_dur:.3f}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ac", "2",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"  [mux] {out_mp4.name}: {seg_dur:.2f}s ({len(scene_frames)} snaps, {out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


def run_capture_and_mux(vo_list: list[tuple[str, Path, float]]) -> list[Path]:
    exe = next((str(p) for p in CHROME_CANDIDATES if p.exists()), None)
    durs = {sid: dur for sid, _, dur in vo_list}
    audios = {sid: ap for sid, ap, _ in vo_list}
    part_paths: list[Path] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=exe) if exe else p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 720})
        page = context.new_page()
        page.add_init_script(CURSOR_INIT_JS)

        print(f"[rec] Loading live site {LIVE_URL}...", flush=True)
        page.goto(LIVE_URL, wait_until="networkidle", timeout=45000)
        page.wait_for_function(
            """() => {
                const el = document.querySelector('[data-testid="pawpularity-score"]');
                return el && /^\\d+(\\.\\d+)?$/.test(el.textContent.trim());
            }""",
            timeout=60000,
        )
        time.sleep(0.4)

        rec = FrameRecorder(page, FRAMES_DIR, target_fps=6.0)

        def record_scene(idx: int, s_id: str, action_fn) -> None:
            seg_dur = durs[s_id] + 0.55
            start_idx = len(rec.frames)
            t_end = time.time() + seg_dur
            print(f"[scene {idx}] {s_id} ({seg_dur:.1f}s)...", flush=True)
            rec.snap()
            action_fn(t_end)
            rec.wait_recording(t_end)
            part_out = TMP_DIR / f"part_{idx:02d}_{s_id}.mp4"
            rec.write_scene_mp4(start_idx, audios[s_id], seg_dur, part_out)
            part_paths.append(part_out)

        # Scene 1: Hook & Live Studio
        def sc1(t_end: float) -> None:
            rec.wait_recording(time.time() + 2.5)
            page.mouse.move(430, 380, steps=8)
            rec.wait_recording(time.time() + 3.0)
            page.mouse.move(960, 420, steps=8)
            rec.wait_recording(min(t_end, time.time() + 4.0))
            page.mouse.move(320, 560, steps=8)

        record_scene(1, "01_hook", sc1)

        # Scene 2: Fresh Upload & 6-Candidate AI Auto-Crop
        def sc2(t_end: float) -> None:
            rec.wait_recording(time.time() + 1.5)
            page.set_input_files('input[type="file"]', str(TEST_IMG))
            rec.snap()
            page.wait_for_function(
                """() => {
                    const el = document.querySelector('[data-testid="pawpularity-score"]');
                    return el && /^\\d+(\\.\\d+)?$/.test(el.textContent.trim());
                }""",
                timeout=30000,
            )
            rec.wait_recording(time.time() + 2.5)
            rec.move_and_click(page.locator('[data-testid="btn-auto-crop"]'), pause_after=0.4)
            page.wait_for_selector('[data-testid="autocrop-result"]', timeout=45000)
            rec.wait_recording(time.time() + 3.0)
            rec.smooth_scroll(540, steps=10)
            rec.wait_recording(time.time() + 4.0)
            rec.smooth_scroll(940, steps=10)
            rec.wait_recording(min(t_end - 1.5, time.time() + 5.0))
            rec.smooth_scroll(0, steps=8)

        record_scene(2, "02_studio_crop", sc2)

        # Scene 3: Supporter Print Card & Sandbox Checkout
        def sc3(t_end: float) -> None:
            name_box = page.locator("#pet-name-input")
            name_box.scroll_into_view_if_needed()
            name_box.fill("Kopi")
            rec.wait_recording(time.time() + 1.8)
            rec.smooth_scroll(320, steps=8)
            rec.wait_recording(time.time() + 1.6)
            rec.move_and_click(page.locator('[data-testid="btn-unlock-card"]'), pause_after=2.2)
            rec.move_and_click(page.get_by_role("button", name="FPX banking"), pause_after=1.4)
            rec.move_and_click(page.get_by_role("button", name="Complete test donation"), pause_after=2.8)
            rec.move_and_click(page.get_by_role("button", name="Done"), pause_after=1.5)

        record_scene(3, "03_card_checkout", sc3)

        # Scene 4: Rescue Radar & Two-Line Shelter Embed
        def sc4(t_end: float) -> None:
            rec.move_and_click(page.locator('[data-testid="tab-radar"]'), pause_after=2.0)
            page.locator('[data-testid="input-pet-age"]').fill("84")
            rec.wait_recording(time.time() + 1.2)
            page.select_option('[data-testid="select-pet-health"]', "3")
            rec.wait_recording(time.time() + 1.2)
            page.select_option('[data-testid="select-pet-vaccinated"]', "2")
            rec.wait_recording(time.time() + 4.0)
            rec.smooth_scroll(720, steps=10)
            rec.wait_recording(time.time() + 5.5)
            rec.smooth_scroll(1240, steps=10)

        record_scene(4, "04_radar_embed", sc4)

        # Scene 5: Sponsor Anti-Abuse Guard
        def sc5(t_end: float) -> None:
            rec.move_and_click(page.locator('[data-testid="tab-guard"]'), pause_after=2.5)
            rec.move_and_click(page.locator('[data-testid="preset-viral_spike"]'), pause_after=4.0)
            rec.move_and_click(page.locator('[data-testid="preset-click_farm"]'), pause_after=4.5)
            rec.move_and_click(page.locator('[data-testid="preset-photo_farmer"]'), pause_after=3.5)

        record_scene(5, "05_guard", sc5)

        # Scene 6: Model & Costs + Live Kaggle Notebook (if public/no login wall)
        def sc6(t_end: float) -> None:
            rec.move_and_click(page.locator('[data-testid="tab-metrics"]'), pause_after=2.8)
            mau_slider = page.locator('input[type="range"]').first
            mau_slider.fill("15000")
            mau_slider.dispatch_event("input")
            rec.wait_recording(time.time() + 4.0)
            rec.smooth_scroll(620, steps=10)
            rec.wait_recording(time.time() + 4.5)
            rec.smooth_scroll(1080, steps=8)
            rec.wait_recording(time.time() + 3.0)
            try:
                page.goto(KAGGLE_NB_URL, wait_until="domcontentloaded", timeout=12000)
                rec.wait_recording(time.time() + 2.5)
                txt = page.locator("body").inner_text(timeout=3000)
                if "FurFund" in txt and "Sign In" not in txt[:180]:
                    rec.smooth_scroll(320, steps=6)
                else:
                    page.go_back(wait_until="domcontentloaded", timeout=8000)
                    rec.snap()
            except Exception:
                pass

        record_scene(6, "06_metrics_close", sc6)

        context.close()
        browser.close()
    return part_paths


def concat_and_verify(part_paths: list[Path]) -> None:
    concat_txt = TMP_DIR / "final_concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in part_paths), encoding="utf-8")
    subprocess.run(
        [
            FFMPEG_EXE, "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c", "copy",
            "-movflags", "+faststart",
            str(OUT_MP4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    proc = subprocess.run([FFMPEG_EXE, "-i", str(OUT_MP4)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    assert m, f"Probe failed:\n{proc.stderr[-300:]}"
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    has_v = "Video: h264" in proc.stderr
    has_a = "Audio: aac" in proc.stderr
    print(f"[final] {OUT_MP4} | duration={dur:.1f}s ({dur/60:.2f}m) | size={size_mb:.2f} MB | h264={has_v} | aac={has_a}")
    assert has_v and has_a, "Missing H.264 video or AAC audio!"
    assert dur < 180.0, f"Video exceeds 3:00 cap ({dur:.1f}s)!"
    assert size_mb > 1.0, f"Video unexpectedly small ({size_mb:.2f} MB)!"

    check_dir = TMP_DIR / "checks"
    check_dir.mkdir(parents=True, exist_ok=True)
    for i, ts in enumerate([6, int(dur * 0.28), int(dur * 0.56), int(dur * 0.84)]):
        out_png = check_dir / f"frame_{i + 1}_{ts}s.png"
        subprocess.run(
            [FFMPEG_EXE, "-y", "-ss", str(ts), "-i", str(OUT_MP4), "-frames:v", "1", str(out_png)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"[checks] Saved 4 verification frames in {check_dir}")


def main() -> None:
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    print("=== 1. Synthesizing Voiceovers ===")
    vo_list = generate_voiceovers()
    print("=== 2. Recording Crisp Live Walkthrough (1280x720) ===")
    parts = run_capture_and_mux(vo_list)
    print("=== 3. Concatenating & Verifying Final MP4 ===")
    concat_and_verify(parts)


if __name__ == "__main__":
    main()
