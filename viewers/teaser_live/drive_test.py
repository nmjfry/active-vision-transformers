"""Drive viewer.html in headless Firefox (through geckodriver, WebDriver over HTTP) and save screenshots: a test of the page.

Start a test server first:  python server.py --bind 127.0.0.1 --port 8814
Run: python3 drive_test.py OUT_DIR [--url http://127.0.0.1:8814/] [--width 1600 --height 950]
It loads the page, waits for the first frame, then walks through a list of steps (a frame, settings, a view), saving a
screenshot after each and printing the page's own error list. Exit code 1 if the page reported an error.
"""
import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--url", default="http://127.0.0.1:8814/")
ap.add_argument("--width", type=int, default=1600)
ap.add_argument("--height", type=int, default=950)
ap.add_argument("--port", type=int, default=4455)
ap.add_argument("--steps", default="all")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
gecko = subprocess.Popen(["geckodriver", "--port", str(args.port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
BASE = f"http://127.0.0.1:{args.port}"


def call(method, path, body=None):
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["value"]


def js(script, *a):
    return call("POST", f"/session/{sid}/execute/sync", {"script": script, "args": list(a)})


def shot(name):
    (out / f"{name}.png").write_bytes(base64.b64decode(call("GET", f"/session/{sid}/screenshot")))
    print("  saved", name + ".png")


def shot_el(name, css):
    """A screenshot of one element."""
    el = call("POST", f"/session/{sid}/element", {"using": "css selector", "value": css})
    eid = list(el.values())[0]
    js("arguments[0].scrollIntoView({block: 'center'})", el)
    time.sleep(0.3)
    (out / f"{name}.png").write_bytes(base64.b64decode(call("GET", f"/session/{sid}/element/{eid}/screenshot")))
    print("  saved", name + ".png")


def wait(cond, what, seconds=40):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if js("return " + cond):
            return
        time.sleep(0.2)
    raise SystemExit(f"timed out waiting for {what}; status: {js('return document.getElementById(\"status\").textContent')}; errors: {js('return window.__errs')}")


def frame(i):
    js("window.__viewer.pause(); window.__viewer.show(arguments[0]);", i)
    wait(f"window.__viewer.st.shown === {i} && !window.__viewer.st.busy", f"frame {i}")
    time.sleep(0.6)                                   # the keyframes' pictures and a few rendered frames


def setting(**kv):
    for k, v in kv.items():
        js("window.__viewer.S[arguments[0]] = arguments[1]; window.__viewer.changed(arguments[0]);", k, v)
    time.sleep(0.5)


sid = None
try:
    for _ in range(50):
        try:
            call("GET", "/status")
            break
        except Exception:
            time.sleep(0.2)
    caps = {"capabilities": {"alwaysMatch": {"browserName": "firefox", "moz:firefoxOptions": {
        "args": ["-headless", f"--width={args.width}", f"--height={args.height}"],
        "prefs": {"webgl.force-enabled": True, "browser.download.folderList": 2, "browser.download.dir": str(out.resolve()),
                  "browser.helperApps.neverAsk.saveToDisk": "image/png,video/webm"}}}}}
    sid = call("POST", "/session", caps)["sessionId"]
    call("POST", f"/session/{sid}/window/rect", {"width": args.width, "height": args.height})
    js("try { localStorage.clear(); } catch (e) {}")
    call("POST", f"/session/{sid}/url", {"url": args.url})
    wait("window.__viewer && window.__viewer.st.shown === 0 && !window.__viewer.st.busy", "the first frame")
    print("status:", js('return document.getElementById("status").textContent'))
    print("WebGL:", js('const c = document.querySelector("#view3d canvas"); const g = c.getContext("webgl2") || c.getContext("webgl"); return g ? g.getParameter(g.VERSION) + " " + c.width + "x" + c.height : "none"'))
    time.sleep(1.0)
    shot("01_frame0")
    frame(300)
    shot("02_frame300")
    print("token boxes at frame 300:", js('return document.getElementById("sGlSub").textContent'))
    print("started from the saved defaults:", js("const v = window.__viewer; return [v.S.bg, v.S.tokScheme, v.S.tokRev, v.S.camCol, v.DEF.bg]"))
    # a keyframe in focus (the third, by its button in the Cameras panel): the phone panel shows its pictures, it is highlighted in 3D
    js("document.querySelectorAll('#camTable input[type=radio]')[3].click()")
    wait("window.__viewer.st.pf === 109 && !window.__viewer.st.busy", "the keyframe's pictures")
    setting(maskMode="glimpses", depthSrc="decoded")
    print("in focus:", js("const v = window.__viewer; return [v.S.focus, v.st.shown, v.st.pf, document.getElementById('capFrame').textContent, document.getElementById('focusName').textContent, document.getElementById('focusInfo').hidden]"))
    shot("02f_frame300_keyframe3_in_focus")
    js("document.querySelector('main .panel').scrollTop = 620")
    time.sleep(0.3)
    shot("02g_cameras_panel")
    js("document.querySelector('main .panel').scrollTop = 0")
    js('document.getElementById("focusClear").click()')
    time.sleep(0.6)
    print("focus left:", js("const v = window.__viewer; return [v.S.focus, v.st.pf, document.getElementById('capFrame').textContent]"))
    setting(maskMode="none")
    setting(tok="chop")
    shot("02b_frame300_cut")
    setting(tok="tokens", tokScheme="pastel")
    shot("02c_frame300_as_read")
    setting(tok="outline", tokScheme="palette", tokLayout="separate")
    shot("02d_frame300_patterns")
    setting(tokLayout="tile64", big=True, res2d=3)
    shot("02e_frame300_large")
    setting(big=False, res2d=2, showHits=True, trail=60)
    shot("03_frame300_hits_trail")
    setting(colour="features", plane="features", showHits=False, trail=0)
    shot("04_frame300_features")
    setting(colour="image", plane="frame", follow="camera")
    shot("05_frame300_through_camera")
    setting(pull=0.35)
    shot("06_frame300_stepped_back")
    setting(follow="free", pull=0, bg="white")
    js("window.__viewer.overview()")
    time.sleep(0.4)
    shot("07_frame300_white")
    # decoded from the features: the depth picture, masks at the glimpses in their own picture, then at a clicked point
    wait("document.getElementById('facts').textContent.includes('Decoding')", "the decoded maps")
    setting(maskMode="glimpses")
    shot("04b_frame300_decoded_depth_glimpse_masks")
    print("note:", js('return document.getElementById("note").textContent'))
    print("captions:", js('return [document.getElementById("capDepth").textContent, document.getElementById("capMask").textContent]'))
    # a plain click on the frame, 30% across and 65% down: the point moves there and the mask is asked for
    js("const c = document.getElementById('img2d'), r = c.getBoundingClientRect(); c.dispatchEvent(new MouseEvent('click', {clientX: r.left + 0.3 * r.width, clientY: r.top + 0.65 * r.height, bubbles: true}));")
    wait("window.__viewer.st.pmask && window.__viewer.st.pmask.i === 300 && !window.__viewer.st.busy", "the mask at the clicked point")
    print("after a click on the frame: mode", js("return window.__viewer.S.maskMode"), "point", js("return window.__viewer.S.prompt"), "caption:", js('return document.getElementById("capMask").textContent'))
    setting(depthSrc="tracker", maskPanel="cutout")
    shot("04c_frame300_point_mask_cutout_tracker_depth")
    js("const c = document.getElementById('mask2d'), r = c.getBoundingClientRect(); c.dispatchEvent(new MouseEvent('click', {clientX: r.left + 0.6 * r.width, clientY: r.top + 0.2 * r.height, bubbles: true}));")
    time.sleep(0.8)
    print("after a click on the mask picture: point", js("return window.__viewer.S.prompt"))
    frame(600)
    wait("window.__viewer.st.pmask && window.__viewer.st.pmask.i === 600", "the mask at the point, frame 600")
    setting(depthSrc="decoded", maskPanel="map", plane="mask")
    shot("04d_frame600_point_mask_decoded_depth")
    for kind in ("depth", "mask"):
        js('document.querySelector(`[data-save="${arguments[0]}"]`).click()', kind)
        time.sleep(1.0)
    js('document.getElementById("promptClear").click()')
    setting(plane="frame")
    print("after clear point: mode", js("return window.__viewer.S.maskMode"), "mask picture hidden:", js('return document.getElementById("figMask").hidden'))
    frame(300)
    # the runtime chart: as it comes, then for a paper (white, serif, the frame interval, other names), and its three saved files
    js("document.getElementById('runtime').open = true")      # the saved defaults may keep this panel closed
    time.sleep(0.4)
    shot_el("05a_runtime_default", "#rtWrap")
    for name in ("rtSaveSvg", "rtSavePng", "rtSaveCsv"):
        js("document.getElementById(arguments[0]).click()", name)
        time.sleep(1.0)
    setting(rtTheme="white", rtFont="serif", rtInterval=True, rtNameTok="aViT-L on the phone", rtNameAgg="tracker on the PC", rtFs=15, rtW=640, rtH=320)
    shot_el("05b_runtime_white_serif", "#rtWrap")
    js('document.getElementById("rtSavePng").click()')
    time.sleep(1.0)
    setting(rtSpread="p80")
    shot_el("05b2_runtime_white_p80", "#rtWrap")
    setting(rtSpread="half", rtTheme="clear-dark", rtRaw=True, rtWin=0, rtNote=False, rtX="frame", rtCursorSave=True)
    shot_el("05c_runtime_raw", "#rtWrap")
    js('document.querySelector("[data-reset=\\"rt\\"]").click()')
    time.sleep(0.4)
    print("runtime chart after reset:", js("const v = window.__viewer; return [v.S.rtTheme, v.S.rtWin, v.S.rtNameTok, v.S.rtColTok]"))
    js("document.querySelector('main .panel').scrollTop = 0")
    # surfels lying in the surface against discs facing the viewer, seen from close by; keyframe 4's glimpse lines (they run towards -z)
    js("const v = window.__viewer; v.overview(); v.cam.position.lerp(v.controls.target, 0.62); v.controls.update(); for (const k of Object.keys(v.S.cams)) v.S.cams[k] = v.S.cams[k].map(() => true); v.buildCamTable(); v.changed('cams');")
    setting(surfels=True, psize=14, showLive=False, edgeCut=0.05)
    shot("06e_frame300_surfels")
    setting(surfels=False)
    shot("06f_frame300_points_facing_viewer")
    setting(surfels=True, psize=7)
    js("window.__viewer.overview()")
    time.sleep(0.4)
    # the glimpse markers: shapes with an edge for the glimpsed points and for the ends of the glimpse lines
    setting(showHits=True)
    shot("06a_frame300_glimpse_markers")
    setting(hitShape="cross", hitSize=7, hitEdge="#ffffff", hitScheme="viridis")
    shot("06a2_frame300_glimpse_markers_cross")
    setting(hitShape="target", hitSize=5, hitEdge="#0e1013", hitScheme="one", showHits=False)
    # the Cameras panel: every keyframe's glimpse lines on, one keyframe's frustum and picture off; colour maps on the colours
    print("cameras at the start:", js("const v = window.__viewer; v.camSel('live'); return JSON.stringify(v.S.cams)"))
    js("const v = window.__viewer; for (const k of Object.keys(v.S.cams)) v.S.cams[k] = v.S.cams[k].map(() => true); v.S.cams.kf01[0] = v.S.cams.kf01[1] = false; v.buildCamTable(); v.changed('cams');")
    setting(rayScheme="viridis", rayW=4, depthMax=1.0)
    shot("06b_frame300_keyframe_lines_by_depth")
    setting(pathScheme="plasma", kfScheme="plasma", camScheme="plasma", hitScheme="turbo", showHits=True, tintScheme="viridis", tint=1, markScheme="viridis", pathW=4)
    shot("06c_frame300_colour_maps")
    js("document.querySelector('main .panel').scrollTop = 560")
    time.sleep(0.3)
    shot("06d_frame300_panels_scrolled")
    js("document.querySelector('main .panel').scrollTop = 0")
    js('document.querySelector("[data-reset=\\"2d\\"]").click(); document.querySelector("[data-reset=\\"3d\\"]").click();')
    setting(showHits=False)
    print("cameras after reset:", js("const v = window.__viewer; return JSON.stringify(v.S.cams)"))
    # the two point filters: fewer points drawn, and the overlay says how many
    setting(bg="dark")
    shot("07a_frame300_unfiltered")
    print("overlay, no filter:", js('return document.getElementById("overlay3d").textContent'))
    for cut in (0.05, 0.1):
        setting(edgeCut=cut)
        time.sleep(0.3)
        print(f"overlay, edge cut {cut}:", js('return document.getElementById("overlay3d").textContent'))
    setting(edgeCut=0.05, farCut=1.0)
    time.sleep(0.3)
    print("overlay, edge cut 0.05 and far cut 1.0:", js('return document.getElementById("overlay3d").textContent'))
    shot("07a2_frame300_filtered")
    setting(edgeCut=0, farCut=99)
    setting(bg="dark", pathSmooth=0, pathAnchor=False)
    shot("07b_frame300_path_as_recorded")
    setting(pathAnchor=True)
    shot("07c_frame300_path_through_keyframes")
    setting(pathSmooth=20, showAhead=True)
    shot("07d_frame300_smooth_20")
    # the style panels: colour map and transparent backdrop for the boxes, thick glimpse lines, sizes and colours in 3D
    setting(pathSmooth=8, showAhead=False, tok="chop", tokScheme="viridis", tokRev=True, tokGap=8, tokBackClear=True, markStyle="ring", markR=14, markW=4,
            rayW=7, rayCol="#ff3d81", camCol="#7CFC00", camW=5, kfCol="#ffd166", kfW=3, pathCol="#ffffff", pathW=4, fdepth=0.2, bgCol="#102040", showHits=True, hitCol="#00e5ff", hitSize=4)
    shot("07e_frame300_restyled")
    js('document.querySelector("[data-reset=\\"2d\\"]").click(); document.querySelector("[data-reset=\\"3d\\"]").click();')
    setting(bg="dark", showHits=False)
    print("after the two resets, settings equal to the defaults:", js("const v = window.__viewer; return ['tokScheme', 'tokGap', 'rayW', 'camCol', 'fdepth', 'markR'].map((k) => v.S[k])"))
    frame(600)
    shot("08_frame600_standin")
    print("note at frame 600:", js('return document.getElementById("note").textContent'))
    setting(standin="keyframe")
    shot("08b_frame600_keyframe")
    setting(standin="none")
    shot("08c_frame600_grey")
    setting(standin="warp", follow="camera", pull=0.3)
    shot("08d_frame600_through_camera")
    setting(follow="free", pull=0, colour="features")
    js("window.__viewer.overview()")
    time.sleep(0.4)
    shot("09_frame600_features")
    setting(colour="image")
    # playing: the frame should advance at about the recorded rate
    frame(100)
    js("window.__viewer.play()")
    time.sleep(3.0)
    i = js("return window.__viewer.st.i")
    js("window.__viewer.pause()")
    t = js("return [window.__viewer.meta.frame[100].time, window.__viewer.meta.frame[arguments[0]].time]", i)
    print(f"played 3.0 s from frame 100: reached frame {i} ({t[1] - t[0]:.2f} s of the recording)")
    # saving: the 3D picture, the frame, the feature map; a short video; a link that brings the state back
    frame(250)
    setting(showHits=True)
    js("window.__viewer.cam.position.x += 0.3; window.__viewer.controls.update()")
    for name in ("save3d", "saveFrame", "saveFeat"):
        js("document.getElementById(arguments[0]).click()", name)
        time.sleep(1.5)
    js('document.getElementById("record").click()')
    time.sleep(2.5)
    js('document.getElementById("record").click()')
    time.sleep(2.0)
    for f in sorted(out.glob("test_run_*")):
        print(f"  downloaded {f.name}: {f.stat().st_size:,} bytes")
    js('document.getElementById("link").click()')
    time.sleep(0.3)
    href = js("return location.href")
    before = js("return [window.__viewer.st.i, window.__viewer.cam.position.toArray(), window.__viewer.S.showHits]")
    call("POST", f"/session/{sid}/url", {"url": "about:blank"})
    js("try { localStorage.clear(); } catch (e) {}")
    call("POST", f"/session/{sid}/url", {"url": href})
    wait("window.__viewer && window.__viewer.st.shown >= 0 && !window.__viewer.st.busy", "the linked frame")
    after = js("return [window.__viewer.st.i, window.__viewer.cam.position.toArray(), window.__viewer.S.showHits]")
    same = before[0] == after[0] and before[2] == after[2] and max(abs(x - y) for x, y in zip(before[1], after[1])) < 1e-3
    print(f"link: {len(href)} characters; frame, view and settings restored: {same} (frame {after[0]})")
    time.sleep(0.8)
    shot("10_from_link")
    errs = js("return window.__errs")
    print("page errors:", errs)
    print("status:", js('return document.getElementById("status").textContent'))
    sys.exit(1 if errs else 0)
finally:
    if sid:
        try:
            call("DELETE", f"/session/{sid}")
        except Exception:
            pass
    gecko.terminate()
