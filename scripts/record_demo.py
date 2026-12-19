"""Records a screen video of the whole FairCKD implementation, from zero.

It minimises every window, opens the project in VS Code (code + the 5 notebooks), runs start.bat
(database + API + Streamlit app), then shows the offline website, the Streamlit app (with a live
fair-vs-unfair comparison), the API (/predict executed live, then the saved predictions from the
database), the installable PWA, and finally runs the automated tests in a terminal.
Don't touch the mouse or keyboard while it runs (about 8-10 minutes).

    python scripts/record_demo.py [OUTPUT.mp4] [--test]
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from tornado.websocket import websocket_connect

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else \
    ROOT.parents[3] / "Demo Video (upgrade-10)" / "FairCKD_Implementation_Demo.mp4"
TEST = "--test" in sys.argv
CODE = str(Path.home() / "AppData/Local/Programs/Microsoft VS Code/bin/code.cmd")
BROWSER = r"C:\Program Files\Google\Chrome\Application\chrome.exe"   # fresh profile: no account shown
PORT = 9334
# a brand-new workspace file each run: VS Code (normal profile, so no sign-in screen) opens the project
# with no previously open tabs
WS = ROOT / ".vscode" / f"FairCKD_demo_{int(time.time())}.code-workspace"   # inside the trusted project folder
WS.write_text(json.dumps({"folders": [{"path": str(ROOT)}],
                          "settings": {"workbench.startupEditor": "none", "editor.fontSize": 15, "chat.disableAIFeatures": True,
                                       "workbench.secondarySideBar.defaultVisibility": "hidden"}}))
OUT.parent.mkdir(parents=True, exist_ok=True)


# a normal user's environment: without this, cmd does not look in the current folder for start.bat
ENV = {k: v for k, v in __import__("os").environ.items() if k.lower() != "nodefaultcurrentdirectoryinexepath"}


def sh(*a, **k):
    return subprocess.Popen(list(a), env=ENV, **k)


def up(url):
    try:
        urllib.request.urlopen(url, timeout=1); return True
    except Exception:
        return False


def minimise_all():
    subprocess.run(["powershell", "-NoProfile", "-c", "(New-Object -ComObject Shell.Application).MinimizeAll()"])


# ------------------------------------------------------------------ browser (visible Edge driven by DevTools)
class Browser:
    async def start(self):
        self.p = sh(BROWSER, "--new-window", "--start-maximized", "--disable-sync", "--guest", f"--remote-debugging-port={PORT}", "--no-first-run",
                    "--no-default-browser-check", f"--user-data-dir={tempfile.mkdtemp()}", "about:blank")
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                url = [t for t in tabs if t["type"] == "page"][0]["webSocketDebuggerUrl"]; break
            except Exception:
                await asyncio.sleep(.5)
        self.ws = await websocket_connect(url, max_message_size=200_000_000); self.n = 0

    async def call(self, method, **params):
        self.n += 1; i = self.n
        await self.ws.write_message(json.dumps({"id": i, "method": method, "params": params}))
        while True:
            m = json.loads(await self.ws.read_message())
            if m.get("id") == i:
                return m.get("result", {})

    async def js(self, code):
        r = await self.call("Runtime.evaluate", expression=code, awaitPromise=True)
        return r.get("result", {}).get("value")

    async def go(self, url, wait=4):
        await self.call("Page.navigate", url=url); await asyncio.sleep(wait)

    async def click(self, text, sel="button, a, summary, span, div.opblock-summary", wait=3):
        code = f"""(() => {{ const els=[...document.querySelectorAll({json.dumps(sel)})]
              .filter(e => e.offsetParent !== null && e.innerText && e.innerText.trim().includes({json.dumps(text)}));
              els.sort((a,b) => a.innerText.length - b.innerText.length);
              if (!els.length) return 'not found';
              els[0].scrollIntoView({{behavior:'smooth', block:'center'}}); els[0].click(); return 'ok'; }})()"""
        r = await self.js(code); print("  click", text, "->", r); await asyncio.sleep(wait)

    async def scroll(self, seconds=12, to_end=True, px=None):
        """Smoothly scrolls the main scrollable area of the page."""
        code = f"""new Promise(res => {{
            const c=[document.scrollingElement,...document.querySelectorAll('section,div,main')]
               .filter(e => e && e.scrollHeight - e.clientHeight > 50 && getComputedStyle(e).overflowY !== 'hidden')
               .sort((a,b) => (b.scrollHeight-b.clientHeight) - (a.scrollHeight-a.clientHeight))[0];
            if (!c) return res('none');
            const total = {px if px else 'c.scrollHeight - c.clientHeight - c.scrollTop'};
            const steps = {int(seconds * 30)}; let k = 0;
            const t = setInterval(() => {{ c.scrollTop += total/steps; if (++k >= steps) {{ clearInterval(t); res('ok'); }} }}, 33);
        }})"""
        await self.js(code)

    async def top(self):
        await self.js("[document.scrollingElement,...document.querySelectorAll('section,div,main')].forEach(e=>{try{e.scrollTop=0}catch(x){}})")


# ------------------------------------------------------------------ the demo
async def demo():
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)

    # 1. Project folder
    log("explorer"); sh("explorer.exe", str(ROOT)); await asyncio.sleep(6)

    # 2. VS Code: the code and the notebooks
    log("vscode"); sh(CODE, "-n", str(WS)); await asyncio.sleep(12)
    files = ["README.md", "fairckd/proposed.py", "fairckd/stats.py", "api/main.py", "app/views/fair_vs_unfair.py",
             "notebooks/01_EDA.ipynb", "notebooks/02_baselines.ipynb", "notebooks/03_proposed_model.ipynb",
             "notebooks/04_evaluation.ipynb", "notebooks/05_SHAP_ablation.ipynb"]
    for f in (files[:2] + files[5:6] if TEST else files):
        log(f"  open {f}"); sh(CODE, "-r", "-g", str(ROOT / f)); await asyncio.sleep(9 if f.endswith("ipynb") else 6)

    # 3. start.bat: database + API + app
    log("start.bat")
    # "call" is needed: typed as a bare word, cmd would read "start.bat" as its built-in START command
    sh("cmd", "/c", "start", "FairCKD start", "cmd", "/k", "call start.bat", cwd=str(ROOT))
    deadline = time.time() + 180
    while time.time() < deadline:
        if up("http://127.0.0.1:8000/health") and up("http://127.0.0.1:8501"):
            break
        await asyncio.sleep(1)
    await asyncio.sleep(8)

    # 4. Browser
    b = Browser(); await b.start(); await asyncio.sleep(2)
    log("website (offline)"); await b.go("http://localhost:8000/website/", 4); await b.scroll(10 if TEST else 55)
    if TEST:
        return
    log("streamlit"); await b.go("http://localhost:8501/", 10); await b.scroll(15)
    for page, secs in (("dataset_analysis", 12), ("fairness_audit", 14), ("bias_mitigation", 14),
                       ("explainability", 14), ("validation", 10)):
        log(f"  {page}"); await b.go(f"http://localhost:8501/{page}", 10); await b.scroll(secs)
    log("  fair_vs_unfair"); await b.go("http://localhost:8501/fair_vs_unfair", 10)
    await b.scroll(4, px=500); await b.click("Compare the two models", "button", 10); await b.scroll(18)

    log("api docs"); await b.go("http://localhost:8000/docs", 5)
    await b.click("/predict", ".opblock-summary", 3)
    await b.click("Try it out", "button", 3)
    await b.click("Execute", "button", 5)
    await b.scroll(6, px=900); await asyncio.sleep(3)
    log("database"); await b.go("http://localhost:8000/predictions", 6)
    await b.go("http://localhost:8000/health", 4)

    log("pwa"); await b.go("http://localhost:8000/app/", 6)
    await b.click("Compare models", "button", 6); await b.scroll(10)

    # 5. Tests
    log("tests")
    sh("cmd", "/c", "start", "FairCKD tests", "cmd", "/k",
       "scripts\\py.bat -m pytest tests/test_api.py tests/test_proposed.py tests/test_stats.py tests/test_nhanes2021.py -q",
       cwd=str(ROOT))
    await asyncio.sleep(75)
    log("done")


def main():
    minimise_all(); time.sleep(2)
    out = OUT.with_name(OUT.stem + "_test.mp4") if TEST else OUT
    rec = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "gdigrab", "-framerate", "15",
                            "-i", "desktop", "-vf", "scale=1600:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
                            "-pix_fmt", "yuv420p", str(out.with_suffix(".mkv"))], stdin=subprocess.PIPE)
    try:
        asyncio.run(demo())
    finally:
        rec.stdin.write(b"q"); rec.stdin.flush(); rec.wait(timeout=60)
        # .mkv survives an interrupted recording; convert to .mp4 for easy playback
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(out.with_suffix(".mkv")),
                        "-c", "copy", "-movflags", "+faststart", str(out)])
        print("saved", out)
        WS.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
