"""Rename videos in a workspace without losing any work.

Renames the clip file and everything keyed by its video id: images/, masks/, rigs/, manifests/,
previews/, image names in database.db and in every sparse/<k>/images.bin, plus image_list.txt,
rig_config.json and reports/reconstruct.json. Then redraws the maps. Afterwards the pipeline
skips the renamed videos (same settings, same images) and --resume keeps all COLMAP results.

Usage:
    python -m pc360.rename_video --work data/work/<ws> --clips data/clips --map renames.json [--dry-run]
renames.json: {"<current file name>.mp4": "<new name without extension>", ...}
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import struct
from pathlib import Path

from .preprocess import video_id_from_path

PREVIEW_SUFFIXES = ("_mask.jpg", "_masks.jpg", "_views.jpg")
BAD_CHARS = set('<>:"/\\|?*')


def plan(work: Path, clips: Path, mapping: dict[str, str]) -> list[tuple[Path, Path, str, str]]:
    """-> [(old clip, new clip, old id, new id)], after checking nothing collides."""
    out = []
    for old_name, new_stem in mapping.items():
        old = clips / old_name
        if not old.exists():
            raise FileNotFoundError(old)
        if BAD_CHARS & set(new_stem):
            raise ValueError(f"not allowed in a Windows file name: {new_stem!r}")
        new = clips / (new_stem + old.suffix)
        if new == old:
            continue
        if new.exists() and new.name.lower() != old.name.lower():
            raise FileExistsError(new)
        out.append((old, new, video_id_from_path(old), video_id_from_path(new)))
    existing = {d.name for d in (work / "images").iterdir()} if (work / "images").exists() else set()
    renamed = {o for _, _, o, n in out if o != n}
    new_ids = [n for _, _, o, n in out if o != n]  # same id (e.g. only case/punctuation): file rename only
    if len(set(new_ids)) != len(new_ids):
        raise ValueError(f"two videos would get the same id: {new_ids}")
    clash = set(new_ids) & (existing | renamed)  # also forbids chains like a->b, b->c
    if clash:
        raise ValueError(f"new ids collide with existing videos: {sorted(clash)}")
    return out


def _new_name(name: str, ids: dict[str, str]) -> str:
    vid, sep, rest = name.partition("/")
    return ids[vid] + sep + rest if vid in ids else name


def _map_json(x, ids: dict[str, str]):
    if isinstance(x, str):
        return _new_name(x, ids)
    if isinstance(x, list):
        return [_map_json(v, ids) for v in x]
    if isinstance(x, dict):
        return {_new_name(k, ids): _map_json(v, ids) for k, v in x.items()}
    return x


def rewrite_images_bin(path: Path, ids: dict[str, str]) -> int:
    """Rewrite image names in a COLMAP images.bin (streaming). Returns the number of renamed images."""
    tmp = path.with_suffix(".bin.tmp")
    changed = 0
    with open(path, "rb") as f, open(tmp, "wb") as g:
        head = f.read(8)
        g.write(head)
        n, = struct.unpack("<Q", head)
        for _ in range(n):
            g.write(f.read(64))  # id, qvec, tvec, camera id
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            old = name.decode("utf-8")
            new = _new_name(old, ids)
            changed += new != old
            g.write(new.encode("utf-8") + b"\0")
            cnt = f.read(8)
            g.write(cnt)
            left = 24 * struct.unpack("<Q", cnt)[0]
            while left:
                chunk = f.read(min(left, 1 << 22))
                g.write(chunk)
                left -= len(chunk)
        if f.read(1):
            raise ValueError(f"{path}: trailing data, unexpected format")
    os.replace(tmp, path)
    return changed


def rename_videos(work: Path, clips: Path, mapping: dict[str, str], dry_run: bool = False) -> list:
    todo = plan(work, clips, mapping)
    for old, new, o, n in todo:
        print(f"{old.name}\n  -> {new.name}\n  id {o} -> {n}")
    if dry_run or not todo:
        return todo
    ids = {o: n for _, _, o, n in todo if o != n}

    # COLMAP data first (fails early if the database is locked by a running COLMAP)
    db = work / "database.db"
    if db.exists():
        con = sqlite3.connect(db)
        with con:
            for o, n in ids.items():
                pre = o + "/"
                cur = con.execute("UPDATE images SET name = ? || substr(name, ?) WHERE substr(name, 1, ?) = ?",
                                  (n + "/", len(pre) + 1, len(pre), pre))
                print(f"database: {cur.rowcount} images renamed for {n}")
        con.close()
    for ib in sorted((work / "sparse").glob("*/images.bin")):
        print(f"{ib.relative_to(work)}: {rewrite_images_bin(ib, ids)} images renamed")

    for old, new, o, n in todo:
        if o == n:
            old.rename(new)
            continue
        for sub in ("images", "masks"):
            if (work / sub / o).exists():
                (work / sub / o).rename(work / sub / n)
        rig = work / "rigs" / f"{o}.json"
        if rig.exists():
            (work / "rigs" / f"{n}.json").write_text(json.dumps(_map_json(json.loads(rig.read_text()), ids), indent=2))
            rig.unlink()
        man = work / "manifests" / f"{o}.json"
        if man.exists():
            d = json.loads(man.read_text())
            d["video_id"] = n
            if "info" in d and "path" in d["info"]:
                d["info"]["path"] = str(Path(d["info"]["path"]).with_name(new.name))
            (work / "manifests" / f"{n}.json").write_text(json.dumps(d, indent=2))
            man.unlink()
        sel = work / "manifests" / f"{o}_select.txt"
        if sel.exists():
            sel.rename(work / "manifests" / f"{n}_select.txt")
        for suf in PREVIEW_SUFFIXES:
            p = work / "previews" / f"{o}{suf}"
            if p.exists():
                p.rename(work / "previews" / f"{n}{suf}")
        old.rename(new)

    lst = work / "image_list.txt"
    if lst.exists():
        lst.write_text("".join(_new_name(l, ids) + "\n" for l in lst.read_text().split()))
    for js in (work / "rig_config.json", work / "reports" / "reconstruct.json"):
        if js.exists():
            js.write_text(json.dumps(_map_json(json.loads(js.read_text()), ids), indent=2))
    redraw_maps(work)
    return todo


def redraw_maps(work: Path) -> None:
    from .model_io import map_preview
    for m in sorted((work / "sparse").glob("*/images.bin")):
        k = m.parent.name
        ply = work / "exports" / f"model_{k}.ply"
        if ply.exists():
            map_preview(m.parent, ply, work / "reports" / f"map_{k}.png")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--map", type=Path, required=True, help="JSON {current file name: new name}")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    rename_videos(a.work, a.clips, json.loads(a.map.read_text(encoding="utf-8")), a.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
