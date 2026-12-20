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
    ROOT.parents[3] / "Demo Video (upgrade-10)" / "FairCKD_Implementation_Demo_v3.mp4"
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


# ------------------------------------------------------------------ real mouse pointer
import ctypes
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass
U32 = ctypes.windll.user32


class _PT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


async def glide(x, y, secs=0.7):
    p = _PT(); U32.GetCursorPos(ctypes.byref(p))
    n = max(int(secs * 60), 1)
    for k in range(1, n + 1):
        f = k / n; f = f * f * (3 - 2 * f)
        U32.SetCursorPos(int(p.x + (x - p.x) * f), int(p.y + (y - p.y) * f)); await asyncio.sleep(secs / n)


# ------------------------------------------------------------------ browser (visible Edge driven by DevTools)
class Browser:
    first = "about:blank"

    async def start(self):
        self.p = sh(BROWSER, "--new-window", "--start-maximized", "--disable-sync", "--guest", f"--remote-debugging-port={PORT}", "--no-first-run", "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding", "--disable-background-timer-throttling",
                    "--no-default-browser-check", f"--user-data-dir={tempfile.mkdtemp()}", self.first)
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
        r = await self.call("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
        return r.get("result", {}).get("value")

    async def go(self, url, wait=4):
        await self.call("Page.navigate", url=url); await asyncio.sleep(wait)

    async def click(self, text, sel="button, a, summary, span, div.opblock-summary", wait=3, css=None):
        """Scrolls the element into view, glides the real mouse pointer onto it, then clicks it.
        Links that would open a new tab are opened in the same tab, so the viewer can follow."""
        find = (f"document.querySelector({json.dumps(css)})" if css else
                f"""[...document.querySelectorAll({json.dumps(sel)})].filter(e => e.offsetParent !== null && e.innerText &&
                   e.innerText.trim().includes({json.dumps(text)})).sort((a,b) => a.innerText.length - b.innerText.length)[0]""")
        r = await self.js(f"""(() => {{ const e = {find}; if (!e) return null; window.__t = e;
               e.scrollIntoView({{block:'center'}}); return 1; }})()""")
        if not r:
            print("  click", text or css, "-> not found"); return False
        await asyncio.sleep(.6)
        pos = await self.js("""(() => { const r = window.__t.getBoundingClientRect(), d = window.devicePixelRatio;
               const top = window.outerHeight - window.innerHeight, side = (window.outerWidth - window.innerWidth) / 2;
               return [(window.screenX + side + r.left + r.width / 2) * d, (window.screenY + top - side + r.top + r.height / 2) * d]; })()""")
        if pos and getattr(self, "parent", None):
            off = await self.parent.js("""(() => { const f = document.querySelector('iframe').getBoundingClientRect(), d = window.devicePixelRatio;
                   return [f.left * d, f.top * d]; })()""")
            ppos = await self.parent.js("""(() => { const d = window.devicePixelRatio, top = window.outerHeight - window.innerHeight,
                   side = (window.outerWidth - window.innerWidth) / 2; return [(window.screenX + side) * d, (window.screenY + top - side) * d]; })()""")
            if off and ppos:
                r = await self.js("(() => { const r = window.__t.getBoundingClientRect(); return [r.left + r.width/2, r.top + r.height/2]; })()")
                d = await self.parent.js("window.devicePixelRatio")
                await glide(ppos[0] + off[0] + r[0] * d, ppos[1] + off[1] + r[1] * d)
        elif pos:
            await glide(*pos)
        await self.js("""(() => { const e = window.__t; if (e.tagName === 'A' && e.href) { e.removeAttribute('target'); }
                          e.click(); })()""")
        print("  click", text or css, "-> ok"); await asyncio.sleep(wait); return True

    async def attach_frame(self, needle, wait=150):
        """The Streamlit Cloud app sits in a same-origin iframe: returns a Browser whose JS runs inside it."""
        for _ in range(wait):
            if await self.js("[...document.querySelectorAll('button')].some(x => /get this app back up/i.test(x.innerText))"):
                await self.click("get this app back up", "button", 3)
            if await self.js("(() => { try { return document.querySelector('iframe').contentDocument"
                             ".querySelectorAll('[data-testid=stSidebarNavLink]').length } catch (e) { return 0 } })()"):
                return Frame(self)
            await asyncio.sleep(1)
        return None

    async def _old_attach_frame(self, needle, wait=150):
        """Returns a Browser bound to the cross-origin iframe whose URL contains needle (Streamlit Cloud app)."""
        for _ in range(wait):
            if await self.js("[...document.querySelectorAll('button')].some(x => /get this app back up/i.test(x.innerText))"):
                await self.click("get this app back up", "button", 3)
            ts = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
            fr = [t for t in ts if t["type"] == "iframe" and needle in t["url"]]
            if fr:
                f = Browser(); f.ws = await websocket_connect(fr[0]["webSocketDebuggerUrl"], max_message_size=200_000_000); f.n = 0
                f.parent = self
                if await f.js("document.querySelectorAll('[data-testid=stSidebarNavLink]').length"):
                    return f
            await asyncio.sleep(1)
        return None

    async def sidebar(self, secs=9):
        """Clicks through every page in the Streamlit sidebar, in order."""
        names = await self.js("[...document.querySelectorAll('[data-testid=stSidebarNavLink]')].map(a => a.innerText.trim())") or []
        print("  sidebar:", names)
        for n in names[1:]:
            await self.click(n, "[data-testid=stSidebarNavLink]", 7); await self.scroll(secs); await self.top()
        return names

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


class Frame(Browser):
    def __init__(self, parent):
        self.parent = parent

    async def js(self, code):
        return await self.parent.js(f"((document) => ({code}))(document.querySelector('iframe').contentDocument)")


# ------------------------------------------------------------------ keep the browser in view
CONSOLES = ("ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "CabinetWClass")


def to_browser():
    """Minimises the terminal and Explorer windows the demo opened, so the browser is visible again."""
    import ctypes.wintypes as W
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, W.HWND, W.LPARAM)
    def cb(h, _):
        c = ctypes.create_unicode_buffer(100); U32.GetClassNameW(h, c, 100)
        if U32.IsWindowVisible(h) and not U32.IsIconic(h) and c.value in CONSOLES:
            found.append(h)
        return True
    U32.EnumWindows(cb, 0)
    for h in found:
        U32.ShowWindow(h, 6)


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
        log(f"  open {f}"); sh(CODE, "-r", "-g", str(ROOT / f)); await asyncio.sleep(5 if f.endswith("ipynb") else 4)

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

    # 4. ONLINE: GitHub repository -> deployed website -> deployed Streamlit app (all by clicking links)
    b = Browser(); b.first = "https://github.com/jimil-jingar/FairCKD-Bias-Mitigation"; await b.start()
    to_browser(); log("github repo"); await asyncio.sleep(7); await b.scroll(8, px=900); await b.top(); await asyncio.sleep(1)
    log("online website")
    if not await b.click("", css='article a[href*="jimil-jingar.github.io"], a[href*="jimil-jingar.github.io"]', wait=7):
        await b.go("https://jimil-jingar.github.io/FairCKD-Bias-Mitigation/", 7)
    await b.scroll(20); await b.top(); await asyncio.sleep(1)
    log("online app"); await b.click("Open Live App", "a", 10)
    f = await b.attach_frame("streamlit.app")
    if f:
        await asyncio.sleep(4); await f.scroll(5); await f.top(); await f.sidebar(5)
    else:
        log("  online app did not load")

    # 5. OFFLINE website: index.html from the project folder (no internet)
    log("offline website"); sh("explorer.exe", str(ROOT / "docs")); await asyncio.sleep(5)
    to_browser(); await b.go((ROOT / "docs" / "index.html").as_uri(), 4)
    await b.scroll(15); await b.top()

    # 6. OFFLINE app: run_app.bat (double-click) starts Streamlit locally
    log("run_app.bat"); sh("explorer.exe", str(ROOT)); await asyncio.sleep(4)
    env = dict(ENV, BROWSER="cmd /c rem %s")          # the demo browser shows the app, not the default browser
    subprocess.Popen(["cmd", "/c", "start", "FairCKD run_app", "cmd", "/k", "call run_app.bat"], cwd=str(ROOT), env=env)
    for _ in range(120):
        if up("http://127.0.0.1:8502"):
            break
        await asyncio.sleep(1)
    await asyncio.sleep(6)
    to_browser(); await b.go("http://localhost:8502/", 10); await b.scroll(6); await b.top()
    await b.click("Fair vs unfair", "[data-testid=stSidebarNavLink]", 9)
    await b.click("Compare the two models", "button", 10); await b.scroll(10)

    # 7. API: run /predict live, then see the saved rows in the database
    log("api"); to_browser(); await b.go("http://localhost:8000/docs", 5)
    await b.click("", css="#operations-default-predict_predict_post .opblock-summary-control", wait=3)
    await b.click("", css="#operations-default-predict_predict_post .try-out__btn", wait=2)
    await b.click("", css="#operations-default-predict_predict_post .execute", wait=4); await b.scroll(5, px=700); await asyncio.sleep(3)
    await b.top(); await b.click("", css="#operations-default-predictions_predictions_get .opblock-summary-control", wait=3)
    await b.click("", css="#operations-default-predictions_predictions_get .try-out__btn", wait=2)
    await b.click("", css="#operations-default-predictions_predictions_get .execute", wait=4); await b.scroll(5, px=800); await asyncio.sleep(3)

    # 8. PWA (installable app) on the same API
    log("pwa"); await b.go("http://localhost:8000/app/", 6)
    await b.click("Compare models", "button", 6); await b.scroll(6)

    # 9. Automated tests
    log("pytest"); sh("cmd", "/c", "start", "FairCKD tests", "cmd", "/k", "call run_tests.bat", cwd=str(ROOT)); await asyncio.sleep(68)

    # 10. Postman collection (newman)
    log("postman")
    sh("cmd", "/c", "start", "FairCKD Postman", "cmd", "/k",
       r"node ..\tools\node\node_modules\newman\bin\newman.js run testing\postman\FairCKD.postman_collection.json", cwd=str(ROOT))
    await asyncio.sleep(14)
    to_browser(); await b.go((ROOT / "testing/postman/report/FairCKD_postman_report.html").as_uri(), 5); await b.scroll(6)

    # 11. JMeter load test
    log("jmeter")
    sh("cmd", "/c", "start", "FairCKD JMeter", "cmd", "/k",
       r"java -jar ..\tools\apache-jmeter-5.6.3\bin\ApacheJMeter.jar -n -t testing\jmeter\fairckd_load_test.jmx -Jusers=20 -Jloops=25 -l %TEMP%\fairckd_demo.jtl",
       cwd=str(ROOT))
    await asyncio.sleep(22)
    to_browser(); await b.go((ROOT / "testing/jmeter/report/html/index.html").as_uri(), 5); await b.scroll(6)

    # 12. Lighthouse
    log("lighthouse"); await b.go((ROOT / "testing/lighthouse/fairckd_app.report.html").as_uri(), 6); await b.scroll(6)
    await b.go((ROOT / "testing/lighthouse/fairckd_website.report.html").as_uri(), 6); await b.scroll(4)

    # 13. DBeaver: the prediction database
    log("dbeaver")
    tools = ROOT.parent / "tools"
    sh(str(tools / "dbeaver" / "dbeaver.exe"), "-data", str(tools / "dbeaver-workspace"), "-nosplash", "-con",
       f"driver=sqlite|database={ROOT / 'data' / 'fairckd.db'}|name=FairCKD predictions DB|openConsole=true|connect=true")
    h = 0
    for _ in range(90):
        h = U32.FindWindowW(None, "DBeaver 26.3.0 - <FairCKD predictions DB> FairCKD predictions DB")
        if h:
            break
        await asyncio.sleep(1)
    if h:
        await asyncio.sleep(4); U32.ShowWindow(h, 3); U32.SetForegroundWindow(h); await asyncio.sleep(2)
        subprocess.run(["powershell", "-NoProfile", "-c", "Set-Clipboard -Value 'SELECT * FROM predictions ORDER BY id DESC;'"])
        await glide(1000, 300); U32.mouse_event(2, 0, 0, 0, 0); U32.mouse_event(4, 0, 0, 0, 0); await asyncio.sleep(1)
        for keys in [(0x11, 0x56), (0x11, 0x0D)]:
            for k in keys: U32.keybd_event(k, 0, 0, 0)
            for k in reversed(keys): U32.keybd_event(k, 0, 2, 0)
            await asyncio.sleep(1.5)
        await asyncio.sleep(12)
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
