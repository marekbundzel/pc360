"""Build the web (YouTube) version of the 360 video + map viewer, with no earth coordinates in it.

<env python> -m pc360.viewer_web --work data/work/<ws> [--viewer viewer] [--youtube viewer_web/youtube.json]
    [--title "Cave 360 viewer"] [--blank "<layer file>=x0,y0,x1,y1" ...] --out viewer_web/site

Reads the local viewer's data.json (pc360.viewer_build) and a clip -> YouTube id table. Positions are shifted so the
first clip's start (the entrance) is (0, 0) and rounded to 1 cm; CRS, UTM zone and anchor are dropped; layer images are
re-encoded without metadata (optionally with rectangles blanked white, e.g. a map title). Output: <out>/public/
(index.html, app.js, style.css, data.json, layers) plus <out>/.gitlab-ci.yml for GitLab Pages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).with_name("viewer_web_app")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--viewer", default="viewer")
    ap.add_argument("--youtube", default="viewer_web/youtube.json")
    ap.add_argument("--title", default="Cave 360 viewer")
    ap.add_argument("--layer-name", action="append", default=[], help="old name=new name")
    ap.add_argument("--blank", action="append", default=[], help="layer file=x0,y0,x1,y1 (pixels, painted white)")
    ap.add_argument("--origin", default="", help="clip whose first position becomes (0, 0) (default: the first clip, e.g. the entrance)")
    ap.add_argument("--out", default="viewer_web/site")
    a = ap.parse_args(argv)
    src = a.work / a.viewer
    D = json.loads((src / "data.json").read_text(encoding="utf-8"))
    yt = {k: v for k, v in json.loads((a.work / a.youtube).read_text(encoding="utf-8")).items() if not k.startswith("_")}
    by = {c["vid"]: c for c in D["clips"]}
    o = by.get(a.origin, D["clips"][0])
    e0, n0 = o["e"][0], o["n"][0]
    out = a.work / a.out
    pub = out / "public"
    if pub.exists():
        shutil.rmtree(pub)
    pub.mkdir(parents=True)
    clips = []
    for vid, y in yt.items():
        c = by[vid]
        t = np.array(c["t"]); keep = np.ones(len(t), bool)
        if "end" in y:
            keep &= t <= y["end"] + 1e-6
        if "start" in y:
            keep &= t >= y["start"] - 1e-6
        r = lambda k, s=1.0, d=0.0: [round((v - d) * s, 2) for v in np.array(c[k])[keep]]
        clips.append(dict(vid=f"c{len(clips) + 1:02d}", name=y["title"], yt=y["id"], start=float(y.get("start", 0)),
                          t=[round(v, 3) for v in t[keep]], e=r("e", d=e0), n=r("n", d=n0), z=r("z"), h=r("h"),
                          oriented=c.get("oriented", True)))
    ren = dict(s.split("=", 1) for s in a.layer_name)
    blanks: dict = {}
    for s in a.blank:
        f, box = s.split("=", 1)
        blanks.setdefault(f, []).append([int(v) for v in box.split(",")])
    layers = []
    for i, L in enumerate(D["layers"]):
        img = cv2.imread(str(src / L["file"]), cv2.IMREAD_UNCHANGED)
        for x0, y0, x1, y1 in blanks.get(L["file"], []):
            img[y0:y1, x0:x1, :3] = 255
        fn = f"layer{i + 1}.png"
        cv2.imwrite(str(pub / fn), img)   # OpenCV writes no text/geo metadata chunks
        layers.append(dict(file=fn, w=L["w"], h=L["h"], res=L["res"], west=round(L["west"] - e0, 3),
                           north=round(L["north"] - n0, 3), name=ren.get(L["name"], L["name"])))
    data = dict(title=a.title, yaw_sign=D.get("yaw_sign", 1), clips=clips, layers=layers)
    (pub / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    # version tag from the content, so browsers fetch the new files after every change (Pages sends max-age=600)
    src = {f: (APP / f).read_text(encoding="utf-8") for f in ("index.html", "app.js", "style.css")}
    ver = hashlib.sha1(("".join(src.values()) + (pub / "data.json").read_text(encoding="utf-8")).encode()).hexdigest()[:10]
    for f, s in src.items():
        (pub / f).write_text(s.replace("{{TITLE}}", a.title), encoding="utf-8")
    (pub / "version.txt").write_text(ver, encoding="ascii")   # read uncached by index.html
    (out / ".gitlab-ci.yml").write_text(
        "pages:\n  stage: deploy\n  script:\n    - echo publishing\n  artifacts:\n    paths:\n      - public\n"
        "  rules:\n    - if: $CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH\n", encoding="utf-8")
    size = sum(p.stat().st_size for p in pub.iterdir()) / 1e6
    print(f"wrote {pub} ({len(clips)} clips, {len(layers)} layers, {size:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
