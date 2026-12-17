---
name: new-cave
description: Run pc360 on a new cave from 360 walk-through videos to a scaled point cloud. Use when the user has new clips (MP4 + original .insv) and wants a model, map or video.
---

# New cave: videos -> scaled point cloud

Follow docs/playbook.md sections 2-4; this is the checklist.

1. `setup.ps1 -CheckOnly`; fix anything missing (explain each download first).
2. Ask the user: cave name to use in shared outputs (neutral), where the clips and the .insv originals are,
   the clip order along the route, where the entrance is, and anything they remember (crawls, junctions,
   pauses between clips, fogged lens). Write it into `data/work/<ws>/project.yaml` (examples/project.example.yaml).
3. Check free disk (~0.5 TB at peak). Tell the user the expected time (1-2 days sparse, ~1 day dense).
4. `python -m pc360.insv_match --clips <dir> --insv <dir>/INSV --out data/work/<ws>/insv_match.json`; show the
   matches; ask about clips without a match.
5. `python -m pc360.pipeline --clips <dir> --work data/work/<ws> --chain 30` in the background. Report from
   `logs/<step>.log`. Resume with `--resume`.
6. `python -m pc360.imu_warp --work data/work/<ws> --model 0 --insv <dir>/INSV --chain`, then `pc360.topview`.
   Show the top view; list the breaks. If there are breaks or several models, use the fix-breaks skill.
7. When the user accepts the shape: `pc360.dense --plan`, then `pc360.dense`, `pc360.dense_merge`.
8. Outputs the user asks for: flythrough (`--smooth 3`), wire_mesh, viewer, georef (private only).
9. Record every run and result in project.yaml; commit code changes.
