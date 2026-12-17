---
name: share-safely
description: Check anything about to leave the computer (git push, web viewer, video, paper figure, issue text) for cave locations and names. Use before every push or publish in pc360.
---

# Share safely (cave locations are sensitive)

Before a push, upload or publication:

1. Search the content for: coordinates (UTM eastings/northings, lat/lon), EPSG/CRS codes, `.prj`/`.pgw`/GeoTIFF
   files, satellite or map tiles, cave names, town or region names, surveyor names and survey titles, clip file
   names that contain place names, video titles. Example:
   `git grep -nIiE "epsg|utm|[0-9]{6,7}\.[0-9]+|<cave name>|<town>"` plus the names in project.yaml.
2. Images: survey maps must have the title, cave name and credits blanked; no north-aligned overlay with a scale
   AND a recognisable outline unless the user accepted that risk.
3. Web viewer: build with pc360.viewer_web (metres from the entrance, no CRS); never publish pc360.viewer data.
4. Git: data/ is ignored; check `git status` and `git diff --cached --stat` for stray files.
5. Tell the user exactly what will be published and where, and wait for a yes.
