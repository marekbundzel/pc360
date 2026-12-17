# Instructions for AI agents working with pc360

pc360 turns 360° walk-through videos of caves (equirectangular MP4 from Insta360 Studio, plus the original .insv
files for IMU data) into one scaled point cloud, maps, fly-through videos and a 360 video viewer.
Read [docs/playbook.md](docs/playbook.md) before a new cave, and [docs/troubleshooting.yaml](docs/troubleshooting.yaml)
when something looks wrong.

## Rules

- **Cave locations are sensitive.** Never put coordinates, CRS codes, satellite maps, cave or town names, or survey
  map titles into anything shared (commits to this repository, web viewers, videos, papers, issue text). Use
  neutral names ("Cave A") and metres from the entrance. Ask the human before publishing anything.
- Free and open-source tools only. Explain each download or install before running it; keep tools in `~/Tools`
  and Python packages in the conda env `pc360`. `setup.ps1 -CheckOnly` shows what is installed.
- Call COLMAP and FFmpeg as external programs (subprocess). Data lives in `data/` (git-ignored), never in `src/`.
- Commit after every working step; never rewrite history.
- Check free disk before big steps (a cave needs ~0.5 TB at peak); ask before deleting anything.
- Keep a `data/work/<ws>/project.yaml` per cave (see `examples/project.example.yaml`): every run, result,
  break, bridge and open question. Read it first when you continue someone else's work.

## Environment

- Python: `~/Tools/miniforge3/envs/pc360/python.exe` (not on PATH). Set `PYTHONPATH=src`.
  NumPy/MKL crashes on Windows with Intel OpenMP: `pc360/__init__.py` sets `MKL_THREADING_LAYER=TBB`;
  standalone scripts must set it before importing numpy.
- COLMAP: `~/Tools/colmap/bin/colmap.exe` (or `PC360_COLMAP`), vocabulary tree in `~/Tools/colmap/vocab`.
- Tests: `python -m pytest -q` (~8 min; one test needs a real clip in `PC360_TEST_CLIP`).

## How to work with the human

- Long jobs (hours to a day) run in the background. Report progress from `data/work/<ws>/logs/<step>.log`,
  not from `pipeline.log`; some steps are silent for hours.
- Test every fix on a small piece first (a cut-out gap, preview stills, a short render) before an overnight run.
- The human checks results visually (top views, CloudCompare, videos) and knows the cave. Show them pictures
  and numbers, ask what they remember about a place (crawl, junction, which passage), and record the answer.
- Be honest about what is unresolved; mark it in project.yaml instead of forcing a fit.

## Map of the code (src/pc360)

| Stage | Modules |
|---|---|
| Frames, masks, rig views | preprocess, geometry, person_mask (optional, PyTorch) |
| Sparse model | pipeline (all steps), reconstruct, add_videos, densify, rename_video |
| Original files, IMU | insv_match, imu_scale |
| Scale, level, joins | imu_warp (piecewise IMU scale), level, piece_warp (in-clip breaks + bridges), join_halves, bridge |
| Dense | dense (chunked COLMAP patch match), dense_merge |
| Outputs | topview, split_export, georef, wire_mesh, flythrough, render_wire, fly_check |
| Viewers | viewer + viewer_app (local), viewer_bundle + viewer_server (Go), viewer_build, viewer_web + viewer_web_app |

Every module has its usage in the docstring at the top (`python -m pc360.<module> -h`).
