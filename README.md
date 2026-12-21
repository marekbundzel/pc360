# pc360: scaled 3D cave maps from 360° walk-through videos

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25500838.svg)](https://doi.org/10.5281/zenodo.25500838)

pc360 turns ordinary 360° videos, filmed while walking through a cave with a consumer camera (Insta360), into one
**scaled point cloud** of the whole cave, plus top-view maps, fly-through videos and a 360 video viewer synced
with the map. Metric scale comes from the camera's own motion sensor (IMU), not from targets.

Tested on two caves of about 600 m of route each (13 and 19 clips): IMU scale agreed with existing survey maps
within 1 %; dense clouds of 14-22 million points at 2 cm.

- Windows 11 x64, Nvidia GPU with CUDA (CPU works for the sparse model, slowly), 64 GB RAM for large caves.
- Free and open-source tools: COLMAP, FFmpeg, Python, OpenCV, Open3D; PyTorch optional.

## Start

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1 -CheckOnly   # what is installed
powershell -ExecutionPolicy Bypass -File setup.ps1 -WithTorch   # install, asking before each download
```

Then read **[docs/playbook.md](docs/playbook.md)**: capture rules (the most important part), the main run, and
how to repair a model that breaks into pieces. [docs/troubleshooting.yaml](docs/troubleshooting.yaml) lists
symptoms and fixes. Working with an AI coding agent? It should read [AGENTS.md](AGENTS.md) first.

## Cave locations

Cave locations are often protected. Nothing in this repository contains real locations, and the shared outputs
(web viewer, videos) are designed to work in metres from the entrance only. Please keep it that way.

## Licence and citation

MIT licence (see [LICENSE](LICENSE)). If you use pc360 in published work, please cite it
(see [CITATION.cff](CITATION.cff); DOI [10.5281/zenodo.25500838](https://doi.org/10.5281/zenodo.25500838) for all versions);
a paper describing the method is in preparation.

Developed with the help of an AI coding assistant (Claude, Anthropic).
