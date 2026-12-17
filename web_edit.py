"""Edit a folder of pictures with an image editor in a web app, one chat per picture, and download the results.

Opens Chromium with its own persistent profile (you sign in to Google once, the first time) and drives
gemini.google.com: for each picture it starts a new chat, attaches the picture, sends the prompt, waits for the
edited image and saves it as <name>.png in the output folder. Pictures that already have a result are skipped, so
a run that stopped (daily limit, closed window) can simply be started again.

The results are ordinary pictures: feed them to import_custom.py as they are.

It reads the page, not an API, so it breaks whenever the web app changes; --debug prints what it sees. Free
accounts have a daily image limit: when the app refuses, the run stops and says how many are done.

Usage: web_edit.py PICTURES_DIR "prompt" [--out DIR] [--profile DIR] [--limit N] [--debug]
"""
import argparse
import base64
import subprocess
import sys
import time
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tga", ".webp", ".tif", ".tiff"}
APP_URL = "https://gemini.google.com/app"
DEFAULT_PROFILE = Path.home() / ".local" / "share" / "pcsx2-upscaler-web-profile"
DEBUG_PORT = 9223
BROWSERS = ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable")
MIN_RESULT_SIDE = 400     # smaller pictures in the answer are icons and avatars, not the result
SETTLE_SECONDS = 4        # the result must stay unchanged this long before it is downloaded
RESULT_TIMEOUT = 240      # seconds to wait for one edit
TEXTBOX = "div[contenteditable='true'][role='textbox'], rich-textarea div[contenteditable='true']"

# Every picture inside the page that is big enough to be a result: its address and size.
LIST_IMAGES = """
(minSide) => [...document.images]
    .filter(i => i.naturalWidth >= minSide && i.naturalHeight >= minSide && (i.src.startsWith('http') || i.src.startsWith('blob:')))
    .map(i => ({src: i.src, w: i.naturalWidth, h: i.naturalHeight}))
"""

# Fetches a picture with the page's own session, so the signed-in cookies go along.
FETCH_BYTES = """
async (url) => {
    const r = await fetch(url, {credentials: 'include'});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return Array.from(new Uint8Array(await r.arrayBuffer()));
}
"""


def find_browser() -> str:
    from shutil import which
    for name in BROWSERS:
        if path := which(name):
            return path
    sys.exit("No Chromium or Chrome found on PATH")


def debug_port_open(port: int) -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1)
        return True
    except OSError:
        return False


def launch_browser(profile: Path) -> subprocess.Popen | None:
    """Start Chromium with its own profile and a debug port, unless one is already listening there."""
    if debug_port_open(DEBUG_PORT):
        return None
    profile.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [find_browser(), f"--remote-debugging-port={DEBUG_PORT}", f"--user-data-dir={profile}",
         "--no-first-run", "--no-default-browser-check", APP_URL],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        if debug_port_open(DEBUG_PORT):
            return proc
        time.sleep(0.5)
    proc.terminate()
    sys.exit("Chromium did not open its debug port")


def signed_in(page) -> bool:
    """Signed in = the page has no sign-in link. (The chat box is shown to visitors too, and the login cookies can
    sit on a country domain like google.com.br that Gemini ignores, so neither says anything.)"""
    try:
        page.wait_for_selector(TEXTBOX, timeout=10000)
    except PlaywrightTimeout:
        return False
    time.sleep(2)
    return page.locator("a[href*='accounts.google.com/ServiceLogin']").count() == 0


def wait_for_sign_in(page) -> None:
    page.goto(APP_URL)
    if signed_in(page):
        return
    print("Sign in to Google in the Chromium window; waiting (up to 10 minutes)...")
    deadline = time.time() + 600
    while time.time() < deadline:
        if signed_in(page):
            time.sleep(2)
            page.goto(APP_URL)
            return
        time.sleep(3)
    sys.exit("Not signed in")


def refusal(page) -> str | None:
    """Text of a limit or refusal message in the page, if there is one."""
    text = page.evaluate("document.body.innerText").lower()
    for marker in ("limit", "limite", "try again tomorrow", "tente novamente amanhã", "can't generate", "não posso gerar"):
        if marker in text:
            return marker
    return None


def attach(page, picture: Path) -> None:
    """Attach a picture through one of the page's file inputs (no button labels involved, so any UI language).
    The inputs differ (pictures, files, folders): try each until the page shows a new picture in the chat box."""
    before = page.evaluate("() => document.images.length")
    inputs = page.locator("input[type=file]")
    accepts = [inputs.nth(n).get_attribute("accept") or "" for n in range(inputs.count())]
    for n in sorted(range(len(accepts)), key=lambda n: "image/" not in accepts[n]):  # the pictures input first
        try:
            inputs.nth(n).set_input_files(str(picture), timeout=5000)
        except PlaywrightError:
            continue
        for _ in range(10):
            if page.evaluate("() => document.images.length") > before:
                return
            time.sleep(1)
    raise RuntimeError("the picture was not attached (no file input took it)")


def send(page, prompt: str) -> None:
    page.keyboard.press("Escape")  # a leftover menu or notice would swallow the typing
    page.locator(TEXTBOX).first.evaluate("e => e.focus()")
    page.keyboard.insert_text(prompt)
    time.sleep(0.5)
    page.keyboard.press("Enter")


def wait_for_result(page, before: set[str], debug: bool) -> dict:
    """The newest big picture that was not on the page before sending, once it has stopped changing."""
    deadline = time.time() + RESULT_TIMEOUT
    last, since = None, time.time()
    while time.time() < deadline:
        new = [i for i in page.evaluate(LIST_IMAGES, MIN_RESULT_SIDE) if i["src"] not in before]
        current = new[-1] if new else None
        if debug and current:
            print(f"    seen {current['w']}x{current['h']} {current['src'][:80]}")
        if current != last:
            last, since = current, time.time()
        elif current and time.time() - since >= SETTLE_SECONDS:
            return current
        if not current and (why := refusal(page)):
            raise RuntimeError(f"the app refused ({why!r} in the page)")
        time.sleep(1)
    raise RuntimeError("no edited image appeared in time")


# Copies a picture out of the page by drawing the element onto a canvas (lossless PNG, at its own size).
GRAB_IMAGE = """
(src) => {
    const img = [...document.images].find(i => i.src === src);
    const canvas = document.createElement('canvas');
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    canvas.getContext('2d').drawImage(img, 0, 0);
    return canvas.toDataURL('image/png');
}
"""


def download(page, image: dict) -> bytes:
    """The picture as PNG bytes. The app shows results as blob: pictures; for a hosted link (googleusercontent
    ends in a size, =s1024-rj) the original is asked for first with =s0."""
    url = image["src"]
    if url.startswith("http") and "googleusercontent.com" in url and "=" in url:
        try:
            return bytes(page.evaluate(FETCH_BYTES, url.split("=")[0] + "=s0"))
        except PlaywrightError:
            pass
    try:
        return base64.b64decode(page.evaluate(GRAB_IMAGE, url).split(",", 1)[1])
    except PlaywrightError as e:
        raise RuntimeError(f"could not download the image: {e}") from e


def edit_one(page, picture: Path, prompt: str, out: Path, debug: bool) -> None:
    page.goto(APP_URL)
    page.wait_for_selector(TEXTBOX, timeout=30000)
    attach(page, picture)
    before = {i["src"] for i in page.evaluate(LIST_IMAGES, 1)}
    send(page, prompt)
    result = wait_for_result(page, before, debug)
    Image.open(BytesIO(download(page, result))).save(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pictures", type=Path)
    ap.add_argument("prompt")
    ap.add_argument("--out", type=Path, help="results folder (default: PICTURES_DIR/edited)")
    ap.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="Chromium profile folder (keeps the sign-in)")
    ap.add_argument("--limit", type=int, help="edit at most this many pictures this run")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    pictures = sorted(p for p in args.pictures.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    out = args.out or args.pictures / "edited"
    out.mkdir(parents=True, exist_ok=True)
    todo = [p for p in pictures if not (out / f"{p.stem}.png").exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(pictures)} pictures, {len(todo)} to edit -> {out}")
    if not todo:
        return

    proc = launch_browser(args.profile)
    done = 0
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{DEBUG_PORT}")
            context = browser.contexts[0]
            page = context.pages[0] if context.pages else context.new_page()
            wait_for_sign_in(page)
            for n, picture in enumerate(todo, 1):
                print(f"[{n}/{len(todo)}] {picture.name}")
                try:
                    edit_one(page, picture, args.prompt, out / f"{picture.stem}.png", args.debug)
                    done += 1
                except (RuntimeError, PlaywrightError) as e:
                    print(f"    failed: {e}")
                    if "refused" in str(e):
                        break
            browser.close()
    finally:
        if proc:
            proc.terminate()
    print(f"{done} of {len(todo)} edited")


if __name__ == "__main__":
    main()
