"""
check_browser.py: proves the browser (WebAssembly) build of the analyzer works.

    python check_browser.py              export to build/, serve it, check it
    python check_browser.py --url URL    check a build that is already served

It opens the page in headless Chrome (through playwright) and checks that the
chart and the "Smallest δ" readout appear, that the Geist font loaded, and that
the page logged no errors. The first load can take a minute or two, because the
browser has to start Python and download numpy, scipy and matplotlib.

    --without FILE   leave FILE out of the exported build (for example
                     repeated.py), to show that the check notices a broken build.
"""
import argparse
import functools
import http.server
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
BUILD = HERE / "build"
MODULES = ["repeated.py", "plots.py"]
FONTS = ["Geist-Regular.ttf", "Geist-Medium.ttf", "Geist-SemiBold.ttf"]
BOOT_MS = 180_000          # the page's first load, in milliseconds


def export_build(leave_out=None):
    """Export app.py to build/ and copy in the files the browser fetches."""
    shutil.rmtree(BUILD, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "marimo", "export", "html-wasm", "app.py",
                    "-o", str(BUILD), "--mode", "run"], cwd=HERE, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for name in MODULES:
        if name != leave_out:
            shutil.copy(HERE / name, BUILD)
    if leave_out != "fonts":
        shutil.copytree(HERE / "fonts", BUILD / "fonts")
    (BUILD / "CLAUDE.md").unlink(missing_ok=True)   # marimo drops this in; it is not part of the site


def serve(folder):
    """Serve a folder on a free port in a background thread; return (server, url)."""
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass                      # no request log lines in the output

    handler = functools.partial(Quiet, directory=str(folder))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)   # port 0: any free port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    return bool(ok)


def run_checks(url):
    problems = []     # console errors, python tracebacks, page errors
    font_files = {}   # font file name -> HTTP status

    def on_console(msg):
        if msg.type == "error" or "findfont" in msg.text or "Traceback" in msg.text \
                or "ModuleNotFoundError" in msg.text:
            problems.append(msg.text)

    def on_response(resp):
        name = resp.url.rsplit("/", 1)[-1]
        if name in FONTS:
            font_files[name] = resp.status

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", on_console)
        page.on("pageerror", lambda err: problems.append(str(err)))
        page.on("response", on_response)
        page.goto(url)

        try:
            page.wait_for_selector('[data-cell-name="chart"] img', state="attached", timeout=BOOT_MS)
            page.get_by_text("Smallest δ").first.wait_for(timeout=BOOT_MS)
            loaded, why = True, ""
        except Exception as err:
            loaded, why = False, f"{type(err).__name__}: {(str(err).splitlines() or [''])[0]}"
        page.wait_for_timeout(1500)       # let any late console messages arrive

        ok = check("the chart appears", loaded and page.locator('[data-cell-name="chart"] img').count() > 0, why)
        ok &= check('the text "Smallest δ" appears', loaded, why)
        ok &= check("no console errors, tracebacks or ModuleNotFoundError",
                    not problems, " | ".join(problems[:3])[:300])
        ok &= check("the three Geist font files are served",
                    all(font_files.get(f) == 200 for f in FONTS), str(font_files))
        # The page's font really loaded. (getComputedStyle would name Geist
        # whether or not it arrived. document.fonts.check() is true only when
        # the Geist faces it needs are loaded, but also when no Geist face is
        # declared at all, so a loaded Geist face is required too.)
        name = "the page's Geist font loaded"
        if loaded:
            font = page.evaluate("""async () => {
                await document.fonts.ready;
                const geist = [...document.fonts].filter(f => f.family.replace(/["']/g, "") === "Geist");
                return {declared: geist.length, loaded: geist.filter(f => f.status === "loaded").length,
                        check: document.fonts.check("14px Geist")};
            }""")
            ok &= check(name, font["loaded"] > 0 and font["check"], str(font))
        else:
            ok &= check(name, False, why or "page never finished loading")
        browser.close()
    return ok


def main():
    if hasattr(sys.stdout, "reconfigure"):   # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="check this address instead of exporting and serving build/")
    ap.add_argument("--without", metavar="FILE", help="leave FILE out of the exported build")
    args = ap.parse_args()

    server = None
    try:
        if args.url:
            url = args.url
        else:
            print("Exporting the build (takes a few seconds)...")
            export_build(args.without)
            server, url = serve(BUILD)
        print(f"Checking {url} (the first load can take a minute or two)...")
        ok = run_checks(url)
    finally:
        if server:
            server.shutdown()
            server.server_close()
    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
