# pc360 playbook: from 360° cave walk-through videos to a scaled 3D map

This is what we learned turning walk-through videos of two caves into scaled point clouds, maps, fly-through
videos and a web viewer. It is written for the person doing the work and for an AI agent helping them.
"Cave A" is about 600 m of filmed route in 19 clips (with a professional survey map and a lidar
scan to compare with). "Cave B" is about 600 m of filmed route in 13 clips, with only a sketch map.

The machine-readable counterparts: [troubleshooting.yaml](troubleshooting.yaml) (symptom → cause → fix) and
[../examples/project.example.yaml](../examples/project.example.yaml) (the record kept per cave).

## 1. What you get, and what it costs

| | Cave A | Cave B |
|---|---|---|
| Clips / images (8 views per frame) | 19 / 39,752 | 13 / 46,984 |
| Sparse model | 7.5 M points, 0.88 px | 9.9 M points, 1.03 px |
| Sparse run (preprocess + match + mapper) | ~10 h + reruns | 22 h + 14 h rerun |
| Dense (GPU patch match, every 2nd frame) | 16.9 h, 22 M points at 2 cm | 20.5 h, 14 M points at 2 cm |
| Scale check against a map | scale 0.99, trails 73 % inside passages | scale 1.00, 65 % inside |

PC used: Windows 11, RTX 4070 (12 GB). The global mapper needed ~62 GB of RAM (it runs on CPU).
Budget **2–3 days of machine time per cave** and keep 300 GB free during a run.

## 2. Capture (the most important part)

Software cannot repair footage that never saw the place twice. Our corrected field rules:

- **Overlap every clip with the previous one.** Before starting a new clip, walk back a few steps into the part the
  last clip already filmed. Both our hardest problems (a passage that never joined, and two clip junctions that
  needed hand-made bridges) came from clips that started where the previous one stopped.
- **Keep recording, and move slowly in tight spots.** Breaks inside a clip happen when tracking is lost: rock
  very close to the lens, dark or fogged views, fast turns. Recording through crawls is right; slow down there.
- **Film a compass, don't speak a heading.** With a 360 camera a spoken bearing is useless (nobody knows which way
  the camera faced). Hold a reasonably large compass level, 30–50 cm from the camera, still for 3–5 s, away
  from headlamp and batteries: at junctions, before and after crawls, at clip ends. The model knows the camera
  orientation in every frame, so the needle in the image gives north in model coordinates.
  (No tool reads it yet; it would have resolved our one unexplained heading error.)
- **Light:** bright, even, moving with the camera. Wipe the lens; a fogged lens cost us 16 s of one clip.
- **Keep the original camera files** (Insta360 .insv + .lrv). Exported MP4s have no IMU data, and the IMU is what
  gives metric scale. Note which original belongs to which exported clip, or let `insv_match` find it.
- **Stop the camera from recording by itself.** Ours recorded three half-hour black files in a bag, most likely
  started by charging from a power bank. That costs battery, card space (8K fills ~28 GB per hour) and heat, and
  leaves confusing files next to the real clips. Before the trip: Power-off Charging = charge only, QuickCapture
  off, voice control off; lock the screen before packing.
- **Record 20-30 min with the camera still** once per trip (on a flat stone, lenses capped, not charging). It gives
  the IMU noise (Allan variance) of that camera at cave temperature, for visual-inertial tools. Ours came from the
  accidental recordings above.
- **Two measured distances** (tape) visible on video are a cheap extra scale check.
- Export from Insta360 Studio as equirectangular MP4 with direction lock / horizon levelling on (this is what the
  pipeline assumes: front fixed in the world, horizon level).

## 3. Setup

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1 -CheckOnly   # what is missing
powershell -ExecutionPolicy Bypass -File setup.ps1 -WithTorch   # installs, asking before each download
```

All commands below run with the env python and `PYTHONPATH=src`:

```powershell
$env:PYTHONPATH = "src"; $py = "$HOME\Tools\miniforge3\envs\pc360\python.exe"
```

Workspace layout (never inside the code folder you share): `data/clips/` (MP4s), `data/clips/INSV/` (originals),
`data/work/<ws>/` (everything the pipeline writes). Expect ~0.5 TB per cave at peak.

## 4. The main run

1. **Match exported clips to originals** (for IMU scale):
   `& $py -m pc360.insv_match --clips data/clips --insv data/clips/INSV --out data/work/<ws>/insv_match.json`.
   It cross-correlates brightness against the .lrv previews and finds clips trimmed out of longer recordings.
   Black or unrelated recordings simply don't match; set those by file name if you know them.
2. **Sparse model, unattended** (preprocess, features, matching inside and across clips, global mapper):
   `& $py -m pc360.pipeline --clips data/clips --work data/work/<ws> --chain 30`
   Watch `data/work/<ws>/logs/<step>.log` (`Get-Content <log> -Wait`), not `pipeline.log`: some steps are silent
   for hours. Use `--resume` after an interruption. Cross-video vocabulary matching and the mapper take most of
   the time; the mapper runs on CPU and needs lots of RAM.
   Add `--auto-densify` when the clips contain crawls, squeezes or fast turns: after matching, every cut between
   consecutive frames of a clip is scored by the verified inliers of the image pairs that span it, and cuts below
   10% of the clip's median get extra frames (±3 s at 6 fps, blur filter off; a second round doubles the rate
   where still weak) before the mapper runs. On a test crawl clip this removed every break (error against a
   visual-inertial track 3.6 m → 0.3-0.7 m) for about twice the images; on a plain walk it adds ~40% images and
   changes nothing. `& $py -m pc360.auto_densify --work data/work/<ws> --dry-run` lists the weak spans of an
   existing workspace without changing it.
3. **Scale and level**: `& $py -m pc360.imu_warp --work data/work/<ws> --model 0 --insv data/clips/INSV --chain`
   → `exports/metric_0/<group>.ply` in metres, Z up, plus `<group>_trail.ply` and `<group>_frames.npz`.
   The scale of the photogrammetric model drifts along a long cave (we saw 7 → 21 m per model unit in one
   model), so the scale is fitted piecewise along the trail, not as one factor. `--chain` lists the breaks.
4. **Look at the result**: `& $py -m pc360.topview --work data/work/<ws> --cloud <ply> --frames <npz>` writes a
   top view with the trails numbered per clip. Check that the route is one continuous line and the shape is
   plausible before going dense.

## 5. When the model breaks (and it will)

How a break shows: the trail jumps, two parts overlap or cross, the IMU scale jumps between pieces, or COLMAP
splits the cave into several models. `imu_warp --chain` and the top view tell you where.

Order of fixes, cheapest first:

1. **Densify** the weak spot: more frames (6 fps instead of 2), blur filter off, and explicit "these two time
   ranges show the same place" links. Spec file:
   ```json
   {"add_frames": [{"video": "clip 05.mp4", "from": 60, "to": 75.5, "fps": 6}],
    "links": [{"a": "clip 04.mp4", "a_from": 80, "a_to": 95, "b": "clip 05.mp4", "b_from": 0, "b_to": 15}]}
   ```
   `& $py -m pc360.densify --work data/work/<ws> --clips data/clips --spec joins.json`, then delete
   `logs/5_mapper.done`, `logs/6_analyze_*.done`, `logs/7_export_*.done` and run the pipeline with `--resume`.
   This fixed fogged-lens gaps and crawl gaps in Cave A, and most breaks in Cave B. Each mapper rerun is many hours.
2. **Add clips** that cover the gap, if you have them: `pc360.add_videos --work ... --videos ... --tag <tag>`.
   (Needs free disk about the size of the database while it rewrites it.)
3. **Bridge model** for a clip junction or a place the big mapper will not join: a small, separate COLMAP model
   of the end of clip A and the start of clip B, made of many narrow views. See §6.
4. **In-clip break without a bridge**: `piece_warp` joins the pieces using the camera orientation on both sides
   (Studio exports are heading-locked: the camera frame drifts only ~0.2°/0.5°/0.9° over 1/3/7 s) and a
   displacement of mean velocity × gap time (tested on artificial gaps: ~0.4 m error for a 3 s gap).
   A break can also be hidden: every frame connected, but the model bent at a weak joint (we saw 62° between two
   consecutive frames). `piece_warp` treats a turn of more than `--break-deg` (default 5°) between consecutive
   frames of a clip as a break and joins it the same way; the report lists it with `turn_deg`.
5. **A short piece with a wrong scale.** Between two breaks inside one clip the mapper can make a piece of a few
   seconds with its own scale, and the IMU windows (30-60 s) are too long to fix it (in Cave B a 5 s piece came out
   six times too big and added 18 m). A visual-inertial odometry track of the same recording gives the scale of such
   a piece: `piece_warp --orb <vid>=<trajectory.txt>` (see §11). Only pieces shorter than `--window` are changed
   (`--orb-all-pieces` for all), and the offsets across that clip's gaps come from the track too.
6. **Accept and document it.** One Cave B clip end still points ~30 m off the sketch; only a compass reading on
   site can decide which is right. Don't hide such things; mark them.

What did **not** work: hoping that more cross-video matching or more mapper time joins parts that were never filmed
from shared viewpoints. In Cave A, 10 weak image pairs (15–22 inliers) were all that linked two halves, and the
mapper ignored them: the two halves came out internally fine but placed arbitrarily relative to each other.

## 6. Bridge models

```powershell
& $py -m pc360.bridge views --gap data/work/<ws>/gap_05_06 --side a --clip "data/clips/clip 05.mp4" --t0 200 --t1 220
& $py -m pc360.bridge views --gap data/work/<ws>/gap_05_06 --side b --clip "data/clips/clip 06.mp4" --t0 0 --t1 20
& $py -m pc360.bridge prep  --gap data/work/<ws>/gap_05_06
& $py -m pc360.bridge run   --gap data/work/<ws>/gap_05_06
```

- Default "ring" layout: 49 views per frame (4 pitch rings × 12 yaws + zenith, 60° FOV, 1400 px), 1 fps,
  ~20 s each side, person masks, pairs only within the same ring across sides. Mapper: minutes to 9 hours.
- If it fails (sides end up in separate models): **aim the views** at one landmark both clips can see (find it in
  a 360 player), use a wider FOV on the side farther away, and turn on contrast enhancement and affine features:
  `views ... --aim "-5,10;15,10;35,10" --fov 75 --size 1000` for side a, `--aim "105,0;120,15" --fov 45` for
  side b, then `prep --clahe`, `run --affine --guided`. This joined our hardest junction (a pale stone seen
  from ~10 m and ~3 m).
- Ceiling views joined the two halves of Cave A, because the floor was full of people and the walls were far.
- Use it: `piece_warp --bridge <vidA>=<vidB>:<gap dir>` (several breaks at once), or
  `join_halves --bridge <gap dir>/sp/0 --base west --move east ...` (two big halves).
- Check the result: the scale ratio between the two sides (Cave A: 1.11), the leftover tilt (< 3°), and the
  distance between the clip ends after joining (4.2 m: plausible for the unfilmed walk).

## 7. Dense cloud, mesh, videos

- `pc360.dense --work ... --model 0 --window-step 2 --plan` shows the chunk plan; without `--plan` it runs
  (resumable; keeps 15 GB free). ~2.7 s per view on an RTX 4070.
- `pc360.dense_merge --work ... --frames <same --frames as for the sparse exports>` → metric dense cloud.
- `pc360.wire_mesh` → Poisson mesh per 40 m tile for wireframe videos. `--fill-dist 2 --clear 0.8 --clear-path
  <camera path> --open x,y,zmin,r` closes holes (only for videos) but keeps the camera path and an entrance shaft open.
- `pc360.flythrough --route full --start-vid <entrance clip> --end hold --smooth 3 --gaze-smooth 6` → MP4
  (GPU point splatting with PyTorch; ~3 min per minute of 4K video). `pc360.fly_check` lists where the camera
  leaves the cloud. Trade-off we learned: pulling the camera towards the operator's real trail keeps it inside
  tunnels but copies the walker's wobble; the viewer complained about jerkiness, so smoothing won (`--smooth 3`).

## 8. Georeferencing (optional) and location privacy

- `pc360.georef` fits anchor + rotation (no scaling) to a georeferenced map GeoTIFF: the trail should lie inside
  the map's passage fill. It reports the best scale too: a free check of the IMU scale (we got 0.99 and 1.00).
- `--crop N` keeps only points within the trail's bounding box + N m. It removes stray points but cuts straight
  edges into real passages; cropping by distance to the trail would be better.
- QGIS: convert the cloud to COPC with PDAL (`readers.ply` → `filters.assign` RGB×257 → `writers.copc`) so QGIS
  can open it without indexing.
- **Cave locations are sensitive.** Shared outputs (web viewer, videos, papers, this repository) use metres from
  the entrance only: no coordinates, no CRS, no satellite map, no cave or town names, survey map titles blanked.
  The web viewer (`pc360.viewer_web`) is built this way; the local viewer (`pc360.viewer`) is not.

## 9. Viewers

- `pc360.viewer`: local 360 video + map viewer (needs 4K H.264 proxies with frequent keyframes; 8K HEVC does not
  seek in browsers). `pc360.viewer_bundle` packages it for Mac and Windows without Python.
- `pc360.viewer_web`: static site for GitLab/GitHub Pages that plays the clips from a YouTube playlist.
  YouTube embeds ignore drags on 360 videos, so the viewer has its own drag layer; YouTube's yaw grows to the left.
  Browsers cache Pages files, so the site loads its files with a content hash.

## 10. Working with an AI agent

What worked well in our sessions:
- The agent runs long jobs in the background and reports from the log files; the human checks results visually
  (top views, CloudCompare, the video) and says what looks wrong. The human's field knowledge (where a crawl was,
  which passage is which) was decisive more than once.
- Every fix was first tested on a small piece (a cut-out gap, a few-minute render, preview stills) before an
  overnight run.
- Record each cave in a `project.yaml` (clips, original files, breaks, bridges, commands, results). It is how
  the next session (or the next person) knows what was already tried.
- Disk: check free space before every big step; ask before deleting anything.

## 11. Checking the result (optional tools)

- **Map score of variants**: `pc360.ablation_score --work ... --map <map.tif> --ref-georef <georef json> --ref ref=<frames>
  --variant <name>=<frames> ...` scores trails (share inside the map's passages, mean distance outside, at scale 1
  and at the best scale). `imu_warp`/`piece_warp` take `--scale-mode window|global|none`, `--window`, `--no-points`
  (trail only, ~1 min) for such tests. In our caves 30 s scale windows beat 60 s on one cave and tied on the other.
- **Lidar score**: `pc360.lidar_prep --in scan.laz --out scan_2cm.ply` (PDAL, thins to 2 cm, prints CRS and bounds),
  `pc360.lidar_score prepare --work ...` once, then `pc360.lidar_score score --work ... --lidar scan_2cm.ply
  --init-georef <georef json> --ref ... --variant ...` (ICP, then cloud-to-lidar distances per 20 m of route,
  completeness). A scan in a local frame (not the georef's CRS) needs `--init` or the FPFH fallback.
- **IMU check**: `pc360.calib_gyro` compares the gyro of an .insv recording with the rotation seen in its raw fisheye
  frames: IMU-to-lens rotation, gyro scale and the time offset (measure it per recording; ours were -8 to -19 ms).
- **Visual-inertial baseline**: `pc360.orbslam_export --insv <f> --calib <calib json> --start s --dur s
  --time-offset <calib_gyro offset> --out <dir>` writes one raw lens of an .insv as a EuRoC dataset (960 px,
  CLAHE) with its IMU and a Kannala-Brandt camera file, for ORB-SLAM3 (mono-inertial). ORB-SLAM3 is GPLv3: install
  and run it yourself as a separate program; pc360 only reads its trajectory text file and never links or ships it.
  On our clips it tracked 89-96 % of the frames with one map per clip and agreed with our scale within 1-6 %,
  but it cannot join clips, so it does not replace the SfM model; it helps where a piece is too short for the IMU scale.
