# Project 2: 3D Hubble & JWST Galaxy Navigator

Interactive 3D WebGL galaxy catalog explorer for **CEG6500 Computer Graphics** by **Xavier Wattermann**.

- **Live Demo (GitHub Pages):** https://xavierwattermann.github.io/project2/
- **Repository:** https://github.com/XavierWattermann/project2

## Overview

Deep-field telescope images (Hubble & JWST) compress ~13 billion years of cosmic history onto a flat 2D plane. This visualizer reconstructs the missing third dimension from spectroscopic and photometric redshifts using Planck 2018 $\Lambda\text{CDM}$ cosmology, allowing you to fly through 3D space and compare apparent angular size against true physical diameter.

### Features
- **9 Multi-Survey Astronomical Catalogs** (see [datasets/README.md](datasets/README.md)), including Hubble UVUDF, JWST JADES DR2/DR3, and HST CANDELS fields.
- **3D Frustum & Relativistic Color Mapping** with toggleable KDTree DBSCAN + Convex Hull cosmic filament envelopes.
- **Node Sizing Modes:** Physical size (kpc), apparent sensor size (FWHM px), Cosmic PageRank hubs, and AB magnitude brightness.
- **Interactive Navigation:** `W`/`A`/`S`/`D` (or arrow keys) + `Q`/`E` + `Shift` boost 3D fly mode, camera presets, redshift depth slicing, and click-to-inspect Galaxy HUD.

## Local Development

Install dependencies and run the local server (loads datasets on demand):

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://localhost:8050`.

### Re-exporting for GitHub Pages

`index.html` at the repository root is a standalone static export (`SERVER_MODE = false`) ready for GitHub Pages. To regenerate it after modifying datasets or `build_navigator.py`:

```bash
python app.py --export
```
