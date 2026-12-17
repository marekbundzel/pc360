---
name: fix-breaks
description: Diagnose and fix breaks in a pc360 model - several COLMAP models, trail jumps, parts placed wrongly, clip junctions that do not join, IMU scale jumps. Use after imu_warp --chain or a top view shows problems.
---

# Fixing breaks

Read docs/troubleshooting.yaml (ids several-models, halves-placed-arbitrarily, in-clip-break,
clip-junction-not-joined) and docs/playbook.md sections 5-6.

1. List the breaks: `imu_warp --chain` output, reports/reconstruct.json (models), the top view. For each break note
   the clip, time, and what the video shows there (open the frames; ask the user what they remember).
2. Classify: in-clip (tracking loss) or clip junction (no overlap / long pause) or two halves never filmed together.
3. Cheapest fix first, tested on a small piece before any overnight run:
   - densify spec (6 fps, blur off, links between clip ends) -> mapper rerun with --resume (hours; back up the
     workspace's database and sparse/ first, after checking disk);
   - in-clip: piece_warp (no rerun needed);
   - junction: `pc360.bridge` ring layout; if the sides stay apart, aimed views at a shared landmark
     (`--aim`, wider FOV on the far side, `prep --clahe`, `run --affine --guided`);
   - two halves: imu_warp groups + join_halves through a bridge.
4. Judge a join by numbers: bridge scale ratio, leftover tilt (< 3 deg), clip-end distance vs the time unfilmed,
   map fit if a map exists. Show the user the top view before and after.
5. If nothing fits, mark the break as unresolved in project.yaml and say what field data would decide it
   (a filmed compass, a tape distance).
