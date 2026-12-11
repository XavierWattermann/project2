#!/usr/bin/env python3
"""
Project 2: Interactive 3D Hubble & JWST Galaxy Navigator
Course: CEG6500 Computer Graphics & Computer Vision
Author: Xavier Wattermann

High-performance multi-dataset 3D WebGL builder:
1. Ingests astronomical catalog datasets (e.g., Hubble UDF Curated, Hubble UDF Complete).
2. Performs 3D Frustum Coordinate Transformation:
   - Preserves relative angular celestial coordinates (RA, Dec)
   - Scales the transverse viewing cone with redshift depth W(z) = 250 + 75z
   - Maps radial lookback distance into an intuitive 3D corridor (Z = 280z)
3. Computes 3D spatial clustering via KDTree DBSCAN and merges all cluster
   Convex Hull envelopes into a single optimized Mesh3d draw call.
4. Encodes relativistic Doppler color-shifting on an opaque Scatter3d fast-path
   (no redundant alpha-blended hit-target overdraw, no 3D hover spikelines).
5. Supports Server Mode (lazy-loading only the active dataset initially for <300 KB
   payload and instant Firefox WebGL performance, swapping via /api/dataset) and
   Static Export Mode (--export for standalone offline HTML).
"""

import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import plotly.graph_objects as go
from scipy.spatial import ConvexHull, KDTree

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Minimal-column Planck 2018 Lambda-CDM fallbacks (if CSV omits precomputed cosmology)
_C_KM_S, _H0, _OMEGA_M, _OMEGA_LAMBDA = 299792.458, 67.4, 0.315, 0.685
_UNIVERSE_AGE_NOW, _HUBBLE_TIME_GYR = 13.79, 14.509


def _quick_cosmology(z):
    steps = 80
    dz = max(z, 0.0) / steps
    zp = (np.arange(steps) + 0.5) * dz
    ez = np.sqrt(_OMEGA_M * (1.0 + zp) ** 3 + _OMEGA_LAMBDA)
    dc = float((_C_KM_S / _H0) * np.sum(dz / ez)) if z > 0 else 0.0
    tl = float(_HUBBLE_TIME_GYR * np.sum(dz / ((1.0 + zp) * ez))) if z > 0 else 0.0
    age = max(0.05, _UNIVERSE_AGE_NOW - tl)
    if z < 0.4:
        epoch = "Nearby Universe"
    elif z < 0.8:
        epoch = "Intermediate Era"
    elif z <= 1.6:
        epoch = "Cosmic Noon Peak"
    elif z <= 3.5:
        epoch = "Turbulent Proto-Disks"
    elif z <= 5.0:
        epoch = "Early Primeval"
    elif z <= 8.0:
        epoch = "Epoch of Reionization"
    else:
        epoch = "Cosmic Dawn (JWST)"
    return dc, dc * 0.00326156, tl, age, epoch


SURVEY_CATALOG_META = {
    "hudf_curated": (
        "Hubble UDF — Curated (2,000 Galaxies)",
        "HUDF Curated (2k)",
        "UVUDF-",
        "High-confidence spectroscopic & clean photometric sample",
    ),
    "hudf_processed": (
        "Hubble UDF — Curated (2,000 Galaxies)",
        "HUDF Curated (2k)",
        "UVUDF-",
        "High-confidence spectroscopic & clean photometric sample",
    ),
    "hudf_complete": (
        "Hubble UDF — Complete Deep Field (9,890 Galaxies)",
        "HUDF Complete (9.9k)",
        "UVUDF-",
        "Full NASA UVUDF deep-field survey down to mag ~30",
    ),
    "hudf_processed_all": (
        "Hubble UDF — Complete Deep Field (9,890 Galaxies)",
        "HUDF Complete (9.9k)",
        "UVUDF-",
        "Full NASA UVUDF deep-field survey down to mag ~30",
    ),
    "jwst_jades_goodss": (
        "JWST JADES DR2 — GOODS-S Deep (3,000 Galaxies)",
        "JWST JADES-S (3k)",
        "JADES-GS-",
        "JWST NIRCam + NIRSpec deep field out to z = 14.67",
    ),
    "jwst_jades_goodsn_spec": (
        "JWST JADES DR3 — GOODS-N NIRSpec (1,029 Galaxies)",
        "JWST JADES-N Spec",
        "JADES-GN-",
        "Pure spectroscopic JWST NIRSpec targets out to z = 10.6",
    ),
    "candels_goodsn": (
        "CANDELS — GOODS-North (3,000 Galaxies)",
        "CANDELS GOODS-N (3k)",
        "CANDELS-GN-",
        "HST WFC3/ACS GOODS-N spectroscopic legacy sample",
    ),
    "candels_uds": (
        "CANDELS — UDS (3,000 Galaxies)",
        "CANDELS UDS (3k)",
        "CANDELS-UDS-",
        "UKIDSS Ultra-Deep Survey multi-wavelength HST catalog",
    ),
    "candels_cosmos": (
        "CANDELS — COSMOS (3,000 Galaxies)",
        "CANDELS COSMOS (3k)",
        "CANDELS-COS-",
        "Cosmic Evolution Survey deep HST WFC3 field",
    ),
    "candels_goodss": (
        "CANDELS — GOODS-South (3,000 Galaxies)",
        "CANDELS GOODS-S (3k)",
        "CANDELS-GS-",
        "Wide GOODS-S CANDELS field surrounding HUDF",
    ),
    "candels_egs": (
        "CANDELS — EGS (3,000 Galaxies)",
        "CANDELS EGS (3k)",
        "CANDELS-EGS-",
        "Extended Groth Strip deep extragalactic survey",
    ),
}

DOPPLER_COLORSCALE = [
    [0.00, "#38bdf8"],  # Cyan/Blue (Nearby Universe)
    [0.15, "#60a5fa"],  # Sky Blue
    [0.35, "#a78bfa"],  # Purple
    [0.55, "#f472b6"],  # Magenta
    [0.75, "#fb923c"],  # Amber
    [1.00, "#ef4444"],  # Deep Red (z > 5)
]


# -----------------------------------------------------------------------------
# 1. Custom KDTree-Accelerated DBSCAN (Zero-dependency, fast)
# -----------------------------------------------------------------------------
def dbscan_clustering(points, eps=65.0, min_samples=8):
    """Density-based spatial clustering to detect real 3D cosmic filaments."""
    tree = KDTree(points)
    n = len(points)
    labels = [-1] * n
    cluster_id = 0
    visited = [False] * n

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neighbors = tree.query_ball_point(points[i], r=eps)
        if len(neighbors) < min_samples:
            continue
        labels[i] = cluster_id
        seed_set = set(neighbors)
        seed_list = list(neighbors)
        idx = 0
        while idx < len(seed_list):
            q = seed_list[idx]
            idx += 1
            if not visited[q]:
                visited[q] = True
                q_nbrs = tree.query_ball_point(points[q], r=eps)
                if len(q_nbrs) >= min_samples:
                    for nbr in q_nbrs:
                        if nbr not in seed_set:
                            seed_set.add(nbr)
                            seed_list.append(nbr)
            if labels[q] == -1:
                labels[q] = cluster_id
        cluster_id += 1
    return labels


def compute_cosmic_pagerank(points_3d, mags, k=10, eps=25.0, damping=0.85, n_iter=15):
    """
    Computes Cosmic Web PageRank centrality over a 3D k-NN gravitational graph:
      W_ij = M_j / (r_ij^2 + eps^2)
    where M_j is a luminosity/mass proxy derived from apparent magnitude.
    """
    n = len(points_3d)
    if n <= 1:
        return np.ones(n, dtype=np.float64)

    k_eff = min(k + 1, n)
    tree = KDTree(points_3d)
    dists, idxs = tree.query(points_3d, k=k_eff)

    # Luminosity / stellar mass proxy: L ~ 10^(-0.4 * (mag - 25))
    mass = np.power(10.0, -0.4 * (np.clip(mags, 16.0, 32.0) - 25.0))

    nbr_dists = dists[:, 1:]
    nbr_idxs = idxs[:, 1:]
    w = mass[nbr_idxs] / (nbr_dists**2 + eps**2)
    row_sums = w.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    trans = w / row_sums

    rank = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - damping) / n
    for _ in range(n_iter):
        rank_next = np.full(n, teleport, dtype=np.float64)
        np.add.at(rank_next, nbr_idxs, damping * (rank[:, None] * trans))
        rank = rank_next

    return rank * n  # Normalized so 1.0 = average centrality


def compute_size_modes(records, points_3d):
    """
    Computes 4 node-sizing arrays (in WebGL marker pixels):
      - d_phys:   Percentile-clamped true physical diameter (kpc)
      - fwhm:     Percentile-clamped apparent sensor angular size (px)
      - pagerank: Percentile-clamped log Cosmic PageRank hub centrality
      - mag:      Percentile-clamped inverse optical apparent magnitude (brightness)
    """
    n = len(records)
    size_min = 2.5 if n < 4000 else 2.0
    size_max = 26.0 if n < 4000 else 21.0

    def percentile_scale(values, p_lo=2.0, p_hi=92.0):
        lo, hi = float(np.percentile(values, p_lo)), float(np.percentile(values, p_hi))
        span = hi - lo
        if span < 1e-6:
            mid = round((size_min + size_max) * 0.5, 2)
            return [mid] * len(values)
        t = np.clip((values - lo) / span, 0.0, 1.0)
        return np.round(size_min + t * (size_max - size_min), 2).tolist()

    d_phys = np.array([r["d_phys_kpc"] for r in records], dtype=np.float64)
    fwhm = np.array([r["fwhm_px"] for r in records], dtype=np.float64)
    mags = np.array([r["mag_f775w"] for r in records], dtype=np.float64)

    pr_rel = compute_cosmic_pagerank(points_3d, mags)
    log_pr = np.log1p(pr_rel * 2.0)

    size_modes = {
        "d_phys": percentile_scale(np.maximum(d_phys, 0.01), p_lo=2.0, p_hi=92.0),
        "fwhm": percentile_scale(np.maximum(fwhm, 0.01), p_lo=2.0, p_hi=92.0),
        "pagerank": percentile_scale(log_pr, p_lo=2.0, p_hi=96.0),
        "mag": percentile_scale(-mags, p_lo=2.0, p_hi=96.0),
    }
    return size_modes, pr_rel


# -----------------------------------------------------------------------------
# 2. Dataset Discovery
# -----------------------------------------------------------------------------
def discover_datasets(base_dir=None):
    """
    Auto-discovers available galaxy datasets in datasets/ (or root fallbacks)
    and assigns survey display names, prefixes, and descriptions.
    """
    if base_dir is None:
        base_dir = SCRIPT_DIR

    datasets = []
    datasets_dir = os.path.join(base_dir, "datasets")

    if os.path.isdir(datasets_dir):
        priority = [
            "hudf_curated.csv",
            "jwst_jades_goodss.csv",
            "jwst_jades_goodsn_spec.csv",
            "candels_goodsn.csv",
            "candels_uds.csv",
            "candels_cosmos.csv",
            "candels_goodss.csv",
            "candels_egs.csv",
            "hudf_complete.csv",
        ]
        found_files = sorted(
            [f for f in os.listdir(datasets_dir) if f.endswith(".csv")]
        )
        ordered_files = [f for f in priority if f in found_files] + [
            f for f in found_files if f not in priority
        ]

        for fname in ordered_files:
            fpath = os.path.join(datasets_dir, fname)
            fid = os.path.splitext(fname)[0]
            if fid in SURVEY_CATALOG_META:
                name, short_name, prefix, desc = SURVEY_CATALOG_META[fid]
            else:
                title = fid.replace("_", " ").title()
                name = f"Survey: {title}"
                short_name = title[:22]
                prefix = fid.upper()[:8] + "-"
                desc = f"Custom catalog from {fname}"

            datasets.append(
                {
                    "id": fid,
                    "name": name,
                    "short_name": short_name,
                    "prefix": prefix,
                    "path": fpath,
                    "description": desc,
                }
            )

    if not datasets:
        p1 = os.path.join(base_dir, "hudf_processed.csv")
        p2 = os.path.join(base_dir, "hudf_processed_all.csv")
        if os.path.exists(p1):
            name, short_name, prefix, desc = SURVEY_CATALOG_META["hudf_curated"]
            datasets.append(
                {
                    "id": "hudf_curated",
                    "name": name,
                    "short_name": short_name,
                    "prefix": prefix,
                    "path": p1,
                    "description": desc,
                }
            )
        if os.path.exists(p2):
            name, short_name, prefix, desc = SURVEY_CATALOG_META["hudf_complete"]
            datasets.append(
                {
                    "id": "hudf_complete",
                    "name": name,
                    "short_name": short_name,
                    "prefix": prefix,
                    "path": p2,
                    "description": desc,
                }
            )

    return datasets


# -----------------------------------------------------------------------------
# 3. Notable Galaxy Extraction Helper
# -----------------------------------------------------------------------------
def extract_notable_galaxies(records, prefix="UVUDF-", max_count=10):
    """Selects milestone galaxies across the cosmic redshift timeline."""
    if not records:
        return []

    classic_ids = [
        "20253",
        "22719",
        "20388",
        "24587",
        "54454",
        "20215",
        "33821",
        "2550",
        "214",
        "10600",
        "2353",
    ]
    catalog_map = {r["id"]: r for r in records}
    picked = []
    seen = set()

    if prefix == "UVUDF-":
        for cid in classic_ids:
            if cid in catalog_map:
                r = catalog_map[cid]
                seen.add(cid)
                picked.append(
                    {
                        "id": cid,
                        "label": f"{prefix}{cid} (z = {r['z']:.3f}, {r['epoch']}, {r['d_phys_kpc']:.1f} kpc)",
                    }
                )
                if len(picked) >= max_count:
                    return picked

    sorted_z = sorted(records, key=lambda x: x["z"])
    percentiles = [0.0, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.96, 1.0]
    for p in percentiles:
        idx = min(int(len(sorted_z) * p), len(sorted_z) - 1)
        r = sorted_z[idx]
        rid = r["id"]
        if rid not in seen:
            seen.add(rid)
            picked.append(
                {
                    "id": rid,
                    "label": f"{prefix}{rid} (z = {r['z']:.3f}, {r['epoch']}, {r['d_phys_kpc']:.1f} kpc)",
                }
            )
        if len(picked) >= max_count:
            break

    return picked


# -----------------------------------------------------------------------------
# 4. Single-Dataset Processor (Returns Optimized 3-Trace Bundle)
# -----------------------------------------------------------------------------
def process_dataset(ds):
    """
    Loads a single dataset CSV (computing Planck 2018 cosmology metrics on the fly
    if minimal columns are supplied), projects 3D frustum coordinates, clusters
    filaments, and compiles 3 lightweight WebGL traces.
    """
    csv_path = ds["path"]
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    prefix = ds.get("prefix", "GAL-")
    records = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                z = float(r["z"])
                ra = float(r["ra"])
                dec = float(r["dec"])
                if not (
                    math.isfinite(z)
                    and math.isfinite(ra)
                    and math.isfinite(dec)
                    and z > 0.0
                ):
                    continue

                if "dist_mpc" in r and r["dist_mpc"]:
                    dc = float(r["dist_mpc"])
                    d_gly = float(r.get("dist_gly") or dc * 0.00326156)
                    tl = float(r.get("lookback_gyr") or _quick_cosmology(z)[2])
                    age = float(r.get("universe_age_gyr") or _quick_cosmology(z)[3])
                    epoch = r.get("epoch") or _quick_cosmology(z)[4]
                else:
                    dc, d_gly, tl, age, epoch = _quick_cosmology(z)

                fwhm_px = float(r["fwhm_px"]) if r.get("fwhm_px") else 10.0
                if "d_phys_kpc" in r and r["d_phys_kpc"]:
                    d_phys = float(r["d_phys_kpc"])
                else:
                    da = dc / (1.0 + z)
                    d_phys = (
                        (fwhm_px * 0.030) * (math.pi / (180.0 * 3600.0)) * da * 1000.0
                    )

                records.append(
                    {
                        "id": str(r["id"]),
                        "ra": ra,
                        "dec": dec,
                        "z": z,
                        "z_type": r.get("z_type") or "Photometric",
                        "dist_mpc": dc,
                        "dist_gly": d_gly,
                        "lookback_gyr": tl,
                        "universe_age_gyr": age,
                        "mag_f775w": (
                            float(r["mag_f775w"]) if r.get("mag_f775w") else 25.5
                        ),
                        "fwhm_px": fwhm_px,
                        "ellipticity": (
                            float(r["ellipticity"]) if r.get("ellipticity") else 0.3
                        ),
                        "theta_deg": (
                            float(r["theta_deg"]) if r.get("theta_deg") else 45.0
                        ),
                        "d_phys_kpc": d_phys,
                        "epoch": epoch,
                    }
                )
            except (ValueError, KeyError):
                continue

    n_galaxies = len(records)

    # 3D Frustum Coordinate Transformation
    ra_vals = [r["ra"] for r in records]
    dec_vals = [r["dec"] for r in records]
    z_vals = [round(r["z"], 3) for r in records]

    ra_mid = float(np.median(ra_vals))
    dec_mid = float(np.median(dec_vals))
    ra_span = max(max(ra_vals) - min(ra_vals), 0.001)
    dec_span = max(max(dec_vals) - min(dec_vals), 0.001)

    vx, vy, vz = [], [], []
    for r in records:
        norm_x = (r["ra"] - ra_mid) / ra_span * 2.0
        norm_y = (r["dec"] - dec_mid) / dec_span * 2.0
        w_z = 250.0 + (r["z"] * 75.0)
        vx.append(round(norm_x * w_z, 2))
        vy.append(round(norm_y * w_z, 2))
        vz.append(round(r["z"] * 280.0, 2))

    points_3d = np.column_stack([vx, vy, vz])

    # 3D Spatial Clustering via KDTree DBSCAN
    min_cluster_size = 8 if n_galaxies < 4000 else 14
    cluster_labels = dbscan_clustering(
        points_3d, eps=65.0, min_samples=min_cluster_size
    )
    unique_clusters = [c for c in set(cluster_labels) if c != -1]

    # Merge all cluster Convex Hulls into ONE single Mesh3d trace using only hull vertices
    hull_x, hull_y, hull_z = [], [], []
    hull_i, hull_j, hull_k = [], [], []
    face_colors = []
    cluster_palette = ["#38bdf8", "#a78bfa", "#fb923c", "#34d399"]
    v_offset = 0
    hull_count = 0

    for cid in unique_clusters:
        pts = points_3d[np.array(cluster_labels) == cid]
        if len(pts) >= 4:
            try:
                hull = ConvexHull(pts)
                uniq_idx = np.unique(hull.simplices)
                remap = {int(old): new for new, old in enumerate(uniq_idx)}
                sub_pts = pts[uniq_idx]
                hull_x.extend(sub_pts[:, 0].round(2).tolist())
                hull_y.extend(sub_pts[:, 1].round(2).tolist())
                hull_z.extend(sub_pts[:, 2].round(2).tolist())
                color = cluster_palette[cid % len(cluster_palette)]
                for tri in hull.simplices:
                    hull_i.append(remap[int(tri[0])] + v_offset)
                    hull_j.append(remap[int(tri[1])] + v_offset)
                    hull_k.append(remap[int(tri[2])] + v_offset)
                    face_colors.append(color)
                v_offset += len(sub_pts)
                hull_count += 1
            except Exception:
                pass

    # Compute all 4 node sizing modes (Physical Size, Apparent Size, Cosmic PageRank, Brightness)
    size_modes, pr_rel = compute_size_modes(records, points_3d)

    # Compact 16-column customdata (single source of truth; no duplicated JS catalog!)
    custom_data = []
    for idx, r in enumerate(records):
        custom_data.append(
            [
                r["id"],
                f"{r['z']:.3f}",
                f"{r['lookback_gyr']:.2f}",
                f"{r['dist_mpc']:,.0f}",
                f"{r['dist_gly']:.1f}",
                f"{r['universe_age_gyr']:.2f}",
                f"{r['mag_f775w']:.2f}",
                f"{r['fwhm_px']:.1f}",
                f"{r['d_phys_kpc']:.2f}",
                r["epoch"],
                f"{r['ellipticity']:.2f}",
                f"{r['theta_deg']:.1f}°",
                r["z_type"],
                round(r["ra"], 4),
                round(r["dec"], 4),
                f"{pr_rel[idx]:.2f}",
            ]
        )

    notable_list = extract_notable_galaxies(records, prefix=prefix, max_count=10)
    initial_id = notable_list[0]["id"] if notable_list else records[0]["id"]
    initial_idx = next(
        (idx for idx, r in enumerate(records) if r["id"] == initial_id), 0
    )

    # Trace 0: Primary Opaque Galaxy Cloud (defaults to True Physical Size scaling)
    primary_trace = dict(
        type="scatter3d",
        x=vx,
        y=vy,
        z=vz,
        mode="markers",
        customdata=custom_data,
        hovertemplate=(
            f"<b>{prefix}%{{customdata[0]}}</b><br>"
            "z = %{customdata[1]} (%{customdata[2]} Gyr ago)<br>"
            "Dist: %{customdata[3]} Mpc | Sensor: %{customdata[7]} px | <b>Physical: %{customdata[8]} kpc</b><br>"
            "Cosmic PageRank: %{customdata[15]}x avg"
            "<extra></extra>"
        ),
        marker=dict(
            size=size_modes["d_phys"],
            color=z_vals,
            cmin=0.0,
            cmax=round(max(z_vals), 3),
            colorscale=DOPPLER_COLORSCALE,
            colorbar=dict(
                title=dict(text="Redshift (z)", font=dict(color="#e5e7eb")),
                thickness=14,
                len=0.55,
                x=0.98,
                tickfont=dict(color="#9ca3af"),
            ),
            opacity=1.0,
        ),
        name=ds["short_name"],
    )

    # Trace 1: Active Selection Reticle (opaque ring avoids forcing 3-pass alpha blending)
    reticle_trace = dict(
        type="scatter3d",
        x=[vx[initial_idx]],
        y=[vy[initial_idx]],
        z=[vz[initial_idx]],
        mode="markers",
        marker=dict(
            size=18,
            symbol="circle-open",
            color="#38bdf8",
            line=dict(color="#38bdf8", width=4),
        ),
        hoverinfo="skip",
        name=f"{ds['short_name']} Reticle",
        showlegend=False,
    )

    # Trace 2: Single Merged Cosmic Filament Mesh3d
    mesh_trace = dict(
        type="mesh3d",
        x=hull_x,
        y=hull_y,
        z=hull_z,
        i=hull_i,
        j=hull_j,
        k=hull_k,
        facecolor=face_colors,
        opacity=0.10,
        flatshading=True,
        lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0, roughness=1.0),
        hoverinfo="skip",
        showlegend=False,
        name=f"{ds['short_name']} Filaments",
    )

    return {
        "id": ds["id"],
        "name": ds["name"],
        "short_name": ds["short_name"],
        "prefix": prefix,
        "description": ds["description"],
        "total": n_galaxies,
        "cluster_count": hull_count,
        "notable": notable_list,
        "size_modes": size_modes,
        "traces": [primary_trace, reticle_trace, mesh_trace],
    }


# -----------------------------------------------------------------------------
# 5. Scene Layout Builder
# -----------------------------------------------------------------------------
def build_scene_layout(updatemenus):
    return dict(
        template="plotly_dark",
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#090b10",
        hoverdistance=10,
        uirevision="deepshift",
        updatemenus=updatemenus,
        scene=dict(
            uirevision="deepshift",
            xaxis=dict(
                title="Sky Transverse (RA)",
                backgroundcolor="#090b10",
                gridcolor="#1f2937",
                showticklabels=False,
                showspikes=False,
            ),
            yaxis=dict(
                title="Sky Transverse (Dec)",
                backgroundcolor="#090b10",
                gridcolor="#1f2937",
                showticklabels=False,
                showspikes=False,
            ),
            zaxis=dict(
                title="Cosmic Lookback Depth (z)",
                backgroundcolor="#090b10",
                gridcolor="#1f2937",
                tickfont=dict(color="#9ca3af"),
                showspikes=False,
            ),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=2.5),
            camera=dict(
                center=dict(x=0.0, y=0.0, z=0.4),
                eye=dict(x=0.0, y=-0.05, z=-0.35),
            ),
        ),
    )


# -----------------------------------------------------------------------------
# 6. Multi-Dataset Navigator Builder
# -----------------------------------------------------------------------------
def build_navigator(
    datasets=None,
    out_html="index.html",
    default_dataset_id=None,
    server_mode=False,
    precomputed=None,
):
    """
    Constructs the 3D WebGL Galaxy Navigator HTML.
    - server_mode=True: Embeds ONLY the active dataset (~300 KB total payload) and
      fetches other datasets dynamically via /api/dataset?id=... on dropdown change.
    - server_mode=False: Embeds all datasets cleanly (3 traces per dataset, no duplicate JSON)
      for standalone offline export.
    """
    print("=" * 72)
    print(
        f" Project 2: Building 3D Galaxy Navigator ({'Server Mode' if server_mode else 'Static Export Mode'})"
    )
    print("=" * 72)

    if datasets is None:
        datasets = discover_datasets()
    elif isinstance(datasets, str):
        fname = os.path.basename(datasets)
        fid = os.path.splitext(fname)[0]
        datasets = [
            {
                "id": fid,
                "name": fid.replace("_", " ").title(),
                "short_name": fid.replace("_", " ").title()[:20],
                "path": datasets,
                "description": f"Dataset loaded from {fname}",
            }
        ]

    if not datasets:
        print("Error: No datasets found.", file=sys.stderr)
        sys.exit(1)

    default_idx = 0
    if default_dataset_id:
        for idx, ds in enumerate(datasets):
            if ds["id"] == default_dataset_id:
                default_idx = idx
                break

    initial_ds = datasets[default_idx]
    fig = go.Figure()
    dataset_metadata = {}
    plotly_buttons = []

    if server_mode:
        # SERVER MODE: Load ONLY the active dataset into initial HTML!
        bundle = (
            precomputed[initial_ds["id"]]
            if precomputed and initial_ds["id"] in precomputed
            else process_dataset(initial_ds)
        )
        print(
            f"[*] Embedding active dataset '{bundle['short_name']}' ({bundle['total']:,} galaxies, 3 traces)."
        )

        for trace_dict in bundle["traces"]:
            fig.add_trace(trace_dict)

        for ds in datasets:
            ds_id = ds["id"]
            b = precomputed.get(ds_id) if precomputed else None
            dataset_metadata[ds_id] = {
                "id": ds_id,
                "name": ds["name"],
                "short_name": ds["short_name"],
                "prefix": ds.get("prefix", "GAL-"),
                "description": ds["description"],
                "total": (
                    b["total"]
                    if b
                    else (bundle["total"] if ds_id == initial_ds["id"] else 0)
                ),
                "primary_trace": 0,
                "reticle_trace": 1,
                "mesh_trace": 2,
                "notable": bundle["notable"] if ds_id == initial_ds["id"] else [],
                "size_modes": (
                    bundle["size_modes"] if ds_id == initial_ds["id"] else None
                ),
            }
            plotly_buttons.append(
                dict(
                    label=f"Dataset: {ds['short_name']}",
                    method="skip",
                    args=[{"dataset": ds_id}],
                )
            )
    else:
        # STATIC EXPORT MODE: Embed each dataset with 3 compact traces (no duplication)
        total_trace_counter = 0
        bundles = []
        for ds_idx, ds in enumerate(datasets):
            ds_id = ds["id"]
            is_active = ds_idx == default_idx
            bundle = (
                precomputed[ds_id]
                if precomputed and ds_id in precomputed
                else process_dataset(ds)
            )
            print(
                f"[{ds_idx + 1}/{len(datasets)}] Packed '{bundle['short_name']}' ({bundle['total']:,} galaxies, {bundle['cluster_count']} clusters)."
            )

            primary_idx = total_trace_counter
            reticle_idx = total_trace_counter + 1
            mesh_idx = total_trace_counter + 2
            ds_traces = [primary_idx, reticle_idx, mesh_idx]

            for trace_dict in bundle["traces"]:
                t_copy = dict(trace_dict)
                t_copy["visible"] = is_active
                fig.add_trace(t_copy)

            total_trace_counter += 3
            bundles.append(
                (ds_id, bundle, ds_traces, primary_idx, reticle_idx, mesh_idx)
            )

        for ds_id, bundle, ds_traces, primary_idx, reticle_idx, mesh_idx in bundles:
            vis_mask = [False] * total_trace_counter
            for t_idx in ds_traces:
                vis_mask[t_idx] = True

            dataset_metadata[ds_id] = {
                "id": ds_id,
                "name": bundle["name"],
                "short_name": bundle["short_name"],
                "prefix": bundle.get("prefix", "GAL-"),
                "description": bundle["description"],
                "total": bundle["total"],
                "primary_trace": primary_idx,
                "reticle_trace": reticle_idx,
                "mesh_trace": mesh_idx,
                "vis_mask": vis_mask,
                "notable": bundle["notable"],
                "size_modes": bundle["size_modes"],
            }
            plotly_buttons.append(
                dict(
                    label=f"Dataset: {bundle['short_name']}",
                    method="update",
                    args=[{"visible": vis_mask}, {"title": dict(text="")}],
                )
            )

    updatemenus = []
    if len(plotly_buttons) > 1:
        updatemenus.append(
            dict(
                type="dropdown",
                direction="down",
                active=default_idx,
                x=0.015,
                y=0.985,
                xanchor="left",
                yanchor="top",
                bgcolor="#111827",
                bordercolor="#374151",
                borderwidth=1,
                font=dict(
                    color="#f3f4f6",
                    size=11,
                    family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
                ),
                buttons=plotly_buttons,
            )
        )

    fig.update_layout(**build_scene_layout(updatemenus))

    plot_div = fig.to_html(
        include_plotlyjs="cdn",
        full_html=False,
        div_id="deepshift-canvas",
        config={
            "responsive": True,
            "displayModeBar": True,
            "displaylogo": False,
            "plotGlPixelRatio": 1,
            "modeBarButtonsToRemove": ["resetCameraLastSave3d"],
        },
    )

    initial_ds_id = initial_ds["id"]
    initial_meta = dataset_metadata[initial_ds_id]
    dataset_json = json.dumps(dataset_metadata)
    dataset_options_html = "".join(
        [
            f'<option value="{ds["id"]}"{" selected" if ds["id"] == initial_ds_id else ""}>{ds["name"]}</option>'
            for ds in datasets
            if ds["id"] in dataset_metadata
        ]
    )

    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Project 2: 3D Hubble & JWST Galaxy Navigator</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: #090b10;
      color: #e5e7eb;
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}

    /* Top Navigation Bar */
    header {{
      background: #0f131a;
      border-bottom: 1px solid #1f2937;
      padding: 10px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      z-index: 100;
    }}
    .brand {{
      display: flex;
      flex-direction: column;
    }}
    .brand h1 {{
      font-size: 17px;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: #f9fafb;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .brand .badge {{
      background: #2563eb;
      color: #ffffff;
      font-size: 10px;
      font-weight: 700;
      padding: 2px 6px;
      border-radius: 4px;
      text-transform: uppercase;
    }}
    .brand p {{
      font-size: 11px;
      color: #9ca3af;
    }}

    /* Controls Bar */
    .controls {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .btn {{
      background: #1f2937;
      color: #f3f4f6;
      border: 1px solid #374151;
      padding: 6px 11px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}
    .btn:hover {{
      background: #374151;
      border-color: #4b5563;
    }}
    .btn.active {{
      background: #2563eb;
      border-color: #3b82f6;
      color: #ffffff;
    }}
    select {{
      background: #1f2937;
      color: #f3f4f6;
      border: 1px solid #374151;
      padding: 6px 10px;
      border-radius: 6px;
      font-size: 12px;
      cursor: pointer;
    }}

    /* Plotly Native Updatemenu (Dataset Dropdown) Styling */
    .updatemenu-container {{
      z-index: 50 !important;
    }}
    .updatemenu-button {{
      background-color: #111827 !important;
      border: 1px solid #374151 !important;
      border-radius: 6px !important;
      padding: 6px 12px !important;
      color: #f3f4f6 !important;
      font-size: 11.5px !important;
      font-weight: 500 !important;
    }}
    .updatemenu-item {{
      background-color: #111827 !important;
      color: #e5e7eb !important;
      font-size: 11.5px !important;
      border-bottom: 1px solid #1f2937 !important;
    }}
    .updatemenu-item:hover {{
      background-color: #2563eb !important;
      color: #ffffff !important;
    }}

    /* Main Viewport Container */
    #main-container {{
      flex: 1;
      display: flex;
      position: relative;
      overflow: hidden;
    }}

    /* 3D WebGL Canvas */
    #canvas-wrapper {{
      flex: 1;
      height: 100%;
      position: relative;
    }}
    #deepshift-canvas {{
      width: 100%;
      height: 100%;
    }}

    /* Loading Overlay */
    #loading-overlay {{
      position: absolute;
      top: 16px;
      left: 50%;
      transform: translateX(-50%);
      background: rgba(17, 24, 39, 0.92);
      border: 1px solid #3b82f6;
      color: #93c5fd;
      padding: 8px 16px;
      border-radius: 8px;
      font-size: 12px;
      font-weight: 600;
      z-index: 90;
      display: none;
    }}

    /* Fly Navigation HUD Pill */
    #fly-hud {{
      position: absolute;
      bottom: 14px;
      left: 16px;
      background: rgba(15, 19, 26, 0.78);
      border: 1px solid #1f2937;
      color: #9ca3af;
      padding: 6px 11px;
      border-radius: 6px;
      font-size: 11px;
      display: flex;
      align-items: center;
      gap: 8px;
      pointer-events: none;
      z-index: 80;
      transition: border-color 0.15s, color 0.15s, background 0.15s;
    }}
    #fly-hud.active {{
      border-color: #38bdf8;
      color: #e0f2fe;
      background: rgba(14, 116, 144, 0.28);
    }}
    kbd {{
      background: #181f2a;
      border: 1px solid #374151;
      border-bottom-width: 2px;
      border-radius: 4px;
      padding: 1px 5px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 10px;
      font-weight: 600;
      color: #e5e7eb;
    }}

    /* Right Sidebar: Galaxy Inspector HUD */
    #inspector {{
      width: 340px;
      background: #0f131a;
      border-left: 1px solid #1f2937;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      overflow-y: auto;
      z-index: 60;
    }}
    .dataset-info-header {{
      background: rgba(17, 24, 39, 0.7);
      border: 1px solid #232d3d;
      border-radius: 6px;
      padding: 8px 10px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .dataset-badge {{
      font-size: 10.5px;
      font-weight: 700;
      color: #38bdf8;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .dataset-count {{
      font-size: 11px;
      color: #9ca3af;
      font-weight: 500;
    }}

    .panel-header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid #1f2937;
      padding-bottom: 8px;
    }}
    .panel-header h2 {{
      font-size: 16px;
      color: #38bdf8;
      font-weight: 700;
    }}
    .badge-z {{
      background: #1e3a8a;
      color: #93c5fd;
      font-size: 11px;
      padding: 3px 8px;
      border-radius: 12px;
      font-weight: 700;
    }}

    /* Notable Galaxy Dropdown */
    .selector-block {{
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .selector-block label {{
      font-size: 11px;
      font-weight: 600;
      color: #9ca3af;
      text-transform: uppercase;
    }}
    .selector-block select {{
      width: 100%;
      background: #181f2a;
      border: 1px solid #283548;
      color: #f3f4f6;
      padding: 7px 10px;
      border-radius: 6px;
      font-size: 12px;
    }}

    /* Metric Grid */
    .metric-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }}
    .metric-card {{
      background: #181f2a;
      border: 1px solid #232d3d;
      border-radius: 6px;
      padding: 8px 10px;
    }}
    .metric-card .label {{
      font-size: 10px;
      color: #9ca3af;
      text-transform: uppercase;
      margin-bottom: 2px;
    }}
    .metric-card .value {{
      font-size: 13px;
      font-weight: 700;
      color: #f3f4f6;
    }}

    /* Thesis Contrast Box */
    .thesis-box {{
      background: rgba(37, 99, 235, 0.10);
      border: 1px solid rgba(59, 130, 246, 0.35);
      border-radius: 8px;
      padding: 10px 12px;
    }}
    .thesis-box h3 {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      color: #60a5fa;
      margin-bottom: 6px;
      letter-spacing: 0.03em;
    }}
    .thesis-row {{
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      margin-bottom: 4px;
    }}
    .thesis-row span:first-child {{
      color: #9ca3af;
    }}
    .thesis-row span:last-child {{
      font-weight: 700;
      color: #f9fafb;
    }}

    /* Morphology Data */
    .morph-row {{
      display: flex;
      justify-content: space-between;
      font-size: 11.5px;
      padding: 4px 0;
      border-bottom: 1px solid #1f2937;
    }}
    .morph-row span:first-child {{ color: #9ca3af; }}
    .morph-row span:last-child {{ color: #e5e7eb; font-weight: 500; }}

    /* Quick Tip */
    .tip {{
      font-size: 11px;
      color: #6b7280;
      line-height: 1.45;
      margin-top: auto;
      padding-top: 10px;
      border-top: 1px solid #1f2937;
    }}
  </style>
</head>
<body>

  <!-- Top Header Navigation -->
  <header>
    <div class="brand">
      <h1>Project 2 <span class="badge">Hubble & JWST</span></h1>
      <p>3D Galaxy Navigator • CEG6500 Computer Graphics</p>
    </div>

    <!-- Controls Bar -->
    <div class="controls">
      <!-- Dataset Selector -->
      <span style="font-size: 11px; color: #9ca3af; text-transform: uppercase; font-weight: 600;">Dataset:</span>
      <select id="dataset-selector" onchange="switchDataset(this.value, true)">
        {dataset_options_html}
      </select>

      <div style="width: 1px; height: 22px; background: #374151; margin: 0 2px;"></div>

      <!-- Node Size / Ranking Mode -->
      <span style="font-size: 11px; color: #9ca3af; text-transform: uppercase; font-weight: 600;">Node Size:</span>
      <select id="size-mode" onchange="setNodeSizeMode(this.value)">
        <option value="d_phys" selected>Physical Size (kpc)</option>
        <option value="fwhm">Apparent Sensor Size (px)</option>
        <option value="pagerank">Cosmic PageRank (Hubs)</option>
        <option value="mag">Brightness (AB mag)</option>
      </select>

      <div style="width: 1px; height: 22px; background: #374151; margin: 0 2px;"></div>

      <!-- Camera Controls -->
      <button class="btn active" id="btn-earth" onclick="setCameraEarth()">Earth View</button>
      <button class="btn" id="btn-orbit" onclick="setCameraOrbit()">Perspective</button>
      <button class="btn" id="btn-top" onclick="setCameraTop()">Top View</button>
      <button class="btn active" id="btn-hulls" onclick="toggleHulls()">Filaments</button>

      <div style="width: 1px; height: 22px; background: #374151; margin: 0 2px;"></div>

      <!-- Depth Slicing Filter -->
      <span style="font-size: 11px; color: #9ca3af; text-transform: uppercase; font-weight: 600;">Depth:</span>
      <select id="depth-filter" onchange="filterRedshift(this.value)">
        <option value="all">All Redshifts</option>
        <option value="nearby">Nearby (z < 0.5)</option>
        <option value="intermediate">Intermediate (0.5 - 1.5)</option>
        <option value="distant">Deep Space (1.5 - 5.0)</option>
        <option value="cosmic_dawn">Cosmic Dawn (z >= 5.0)</option>
      </select>
    </div>
  </header>

  <!-- Main Viewport Split -->
  <div id="main-container">

    <!-- 3D WebGL Canvas Area -->
    <div id="canvas-wrapper">
      <div id="loading-overlay">Loading dataset...</div>
      <div id="fly-hud">
        <span id="fly-status"><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> Fly</span>
        <span>&bull;</span>
        <span><kbd>Q</kbd>/<kbd>E</kbd> Down/Up</span>
        <span>&bull;</span>
        <span><kbd>Shift</kbd> Boost</span>
      </div>
      {plot_div}
    </div>

    <!-- Right Sidebar: Galaxy Inspector HUD -->
    <div id="inspector">
      <!-- Active Dataset Info Header -->
      <div class="dataset-info-header">
        <span class="dataset-badge" id="hud-dataset-badge">{initial_meta['short_name']}</span>
        <span class="dataset-count" id="hud-catalog-count">{initial_meta['total']:,} Galaxies</span>
      </div>

      <!-- Quick Galaxy Dropdown -->
      <div class="selector-block">
        <label for="galaxy-select">Select Galaxy:</label>
        <select id="galaxy-select" onchange="selectGalaxyById(this.value)">
        </select>
      </div>

      <div class="panel-header">
        <h2 id="hud-id">UVUDF-20253</h2>
        <span class="badge-z" id="hud-zbadge">z = 0.081</span>
      </div>

      <!-- Core Metrics -->
      <div class="metric-grid">
        <div class="metric-card">
          <div class="label">Redshift</div>
          <div class="value" id="hud-z">z = 0.081</div>
        </div>
        <div class="metric-card">
          <div class="label">Lookback Time</div>
          <div class="value" id="hud-lookback">1.11 Gyr ago</div>
        </div>
        <div class="metric-card">
          <div class="label">Comoving Distance</div>
          <div class="value" id="hud-dist">353 Mpc (1.2 Gly)</div>
        </div>
        <div class="metric-card">
          <div class="label">Age of Universe</div>
          <div class="value" id="hud-age">12.68 Gyr old</div>
        </div>
      </div>

      <!-- Core Scientific Thesis Contrast Box -->
      <div class="thesis-box">
        <h3>Physical vs. Apparent Size</h3>
        <div class="thesis-row">
          <span>Sensor Angular Size:</span>
          <span id="hud-fwhm">95.9 px</span>
        </div>
        <div class="thesis-row">
          <span>True Physical Diameter:</span>
          <span id="hud-phys" style="color: #60a5fa;">4.56 kpc</span>
        </div>
        <div class="thesis-row">
          <span>Optical Brightness:</span>
          <span id="hud-mag">18.62 AB mag</span>
        </div>
        <div class="thesis-row">
          <span>Cosmic PageRank:</span>
          <span id="hud-pagerank" style="color: #a78bfa;">1.00x avg</span>
        </div>
      </div>

      <!-- Morphology & Astrometry -->
      <div>
        <div style="font-size: 11px; font-weight: 700; color: #9ca3af; text-transform: uppercase; margin-bottom: 6px;">
          Morphology & Coordinates
        </div>
        <div class="morph-row">
          <span>Ellipticity (e = 1 - b/a):</span>
          <span id="hud-ellip">0.268</span>
        </div>
        <div class="morph-row">
          <span>Position Angle (θ):</span>
          <span id="hud-theta">61.6°</span>
        </div>
        <div class="morph-row">
          <span>Redshift Measurement:</span>
          <span id="hud-ztype">Photometric (Z_BPZ)</span>
        </div>
        <div class="morph-row">
          <span>Celestial Coordinates:</span>
          <span id="hud-coords">RA 53.1438°, Dec -27.8135°</span>
        </div>
      </div>

      <!-- Instructions Tip -->
      <div class="tip">
        Click any galaxy in the 3D scene to inspect details or choose from the list above.<br><br>
        Fly: <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> / Arrows &bull; <kbd>Q</kbd>/<kbd>E</kbd> Down/Up &bull; <kbd>Shift</kbd> Boost<br>
        Rotate: Left drag &bull; Pan: Right drag &bull; Zoom: Scroll wheel
      </div>
    </div>

  </div>

  <script>
    const SERVER_MODE = {"true" if server_mode else "false"};
    const DATASETS = {dataset_json};
    let currentDatasetKey = "{initial_ds_id}";
    let currentSizeMode = "d_phys";
    let activeCatalog = {{}};
    let originalTracesByDataset = {{}};
    let activeOriginalTrace = null;
    let hullsVisible = true;
    let lastReticleId = null;
    let pendingClickId = null;
    let pointerDownPos = null;
    let lastClickWindowUntil = 0;
    let reticleRaf = null;

    function getGraph() {{
      return document.getElementById("deepshift-canvas");
    }}

    function buildRecordFromPoint(pt, x, y, z) {{
      return {{
        id: pt[0], z: pt[1], lookback: pt[2], dist_mpc: pt[3], dist_gly: pt[4],
        age: pt[5], mag: pt[6], fwhm: pt[7], d_phys: pt[8], epoch: pt[9],
        ellip: pt[10], theta: pt[11], z_type: pt[12], ra: pt[13], dec: pt[14],
        pagerank: pt[15] || "1.00",
        vx: x, vy: y, vz: z
      }};
    }}

    function rebuildActiveCache() {{
      activeCatalog = {{}};
      const graph = getGraph();
      const ds = DATASETS[currentDatasetKey];
      if (!graph || !graph.data || !ds) return;

      const trace = graph.data[ds.primary_trace];
      if (!trace || !trace.customdata) return;

      if (SERVER_MODE || !originalTracesByDataset[currentDatasetKey]) {{
        originalTracesByDataset[currentDatasetKey] = {{
          x: trace.x.slice(),
          y: trace.y.slice(),
          z: trace.z.slice(),
          color: trace.marker.color.slice(),
          size: trace.marker.size.slice(),
          customdata: trace.customdata.slice()
        }};
      }}
      activeOriginalTrace = originalTracesByDataset[currentDatasetKey];

      const cd = activeOriginalTrace.customdata;
      const xs = activeOriginalTrace.x, ys = activeOriginalTrace.y, zs = activeOriginalTrace.z;
      for (let i = 0; i < cd.length; i++) {{
        const pt = cd[i];
        activeCatalog[pt[0]] = buildRecordFromPoint(pt, xs[i], ys[i], zs[i]);
      }}
    }}

    function applyCamera(cam) {{
      stopFlyLoop();
      const graph = getGraph();
      if (!graph || typeof Plotly === 'undefined') return;
      Plotly.relayout(graph, {{ "scene.camera": cam }});
    }}

    function setCameraEarth() {{
      applyCamera({{ center: {{ x: 0.0, y: 0.0, z: 0.4 }}, eye: {{ x: 0.0, y: -0.05, z: -0.35 }} }});
      updateCamBtn("btn-earth");
    }}

    function setCameraOrbit() {{
      applyCamera({{ center: {{ x: 0.0, y: 0.0, z: 0.4 }}, eye: {{ x: 1.6, y: -1.6, z: 0.8 }} }});
      updateCamBtn("btn-orbit");
    }}

    function setCameraTop() {{
      applyCamera({{ center: {{ x: 0.0, y: 0.0, z: 0.4 }}, eye: {{ x: 0.0, y: -0.01, z: 2.2 }} }});
      updateCamBtn("btn-top");
    }}

    function updateCamBtn(id) {{
      ["btn-earth", "btn-orbit", "btn-top"].forEach(b => {{
        const el = document.getElementById(b);
        if (el) el.classList.remove("active");
      }});
      const target = document.getElementById(id);
      if (target) target.classList.add("active");
    }}

    function toggleHulls() {{
      hullsVisible = !hullsVisible;
      const btn = document.getElementById("btn-hulls");
      if (btn) btn.classList.toggle("active", hullsVisible);

      const graph = getGraph();
      const ds = DATASETS[currentDatasetKey];
      if (graph && ds && typeof Plotly !== 'undefined') {{
        Plotly.restyle(graph, {{ visible: hullsVisible }}, [ds.mesh_trace]);
      }}
    }}

    function syncHudMetadata(ds) {{
      const headerSel = document.getElementById("dataset-selector");
      if (headerSel && headerSel.value !== ds.id) headerSel.value = ds.id;

      const badge = document.getElementById("hud-dataset-badge");
      if (badge) badge.innerText = ds.short_name;
      const countEl = document.getElementById("hud-catalog-count");
      if (countEl) countEl.innerText = ds.total.toLocaleString() + " Galaxies";

      const notableSel = document.getElementById("galaxy-select");
      if (notableSel) {{
        notableSel.innerHTML = "";
        (ds.notable || []).forEach(n => {{
          const opt = document.createElement("option");
          opt.value = n.id;
          opt.innerText = n.label;
          notableSel.appendChild(opt);
        }});
      }}

      const depthFilter = document.getElementById("depth-filter");
      if (depthFilter) depthFilter.value = "all";

      const sizeSel = document.getElementById("size-mode");
      if (sizeSel && sizeSel.value !== currentSizeMode) sizeSel.value = currentSizeMode;
    }}

    // Switch active node sizing / ranking mode (client-side instant Plotly restyle)
    function setNodeSizeMode(mode) {{
      const ds = DATASETS[currentDatasetKey];
      if (!ds || !ds.size_modes || !ds.size_modes[mode]) return;
      currentSizeMode = mode;

      if (activeOriginalTrace) {{
        activeOriginalTrace.size = ds.size_modes[mode].slice();
      }}
      const depthFilter = document.getElementById("depth-filter");
      filterRedshift(depthFilter ? depthFilter.value : "all");
    }}

    // Switch active dataset (supports both Server Mode lazy-fetch and Static Export Mode)
    async function switchDataset(datasetKey, updatePlotly = true) {{
      if (!DATASETS[datasetKey]) return;
      stopFlyLoop();
      const ds = DATASETS[datasetKey];
      const graph = getGraph();
      if (reticleRaf) {{
        cancelAnimationFrame(reticleRaf);
        reticleRaf = null;
      }}
      lastReticleId = null;
      pendingClickId = null;
      lastClickWindowUntil = 0;

      if (SERVER_MODE && updatePlotly) {{
        if (datasetKey === currentDatasetKey && graph && graph.data.length > 0) return;

        const loader = document.getElementById("loading-overlay");
        if (loader) loader.style.display = "block";

        try {{
          const resp = await fetch("/api/dataset?id=" + encodeURIComponent(datasetKey));
          if (!resp.ok) throw new Error("Failed to fetch dataset");
          const bundle = await resp.json();

          currentDatasetKey = datasetKey;
          ds.total = bundle.total;
          ds.notable = bundle.notable;
          ds.size_modes = bundle.size_modes;

          // Apply active node sizing mode & hull visibility state before rendering
          if (ds.size_modes && ds.size_modes[currentSizeMode]) {{
            bundle.traces[0].marker.size = ds.size_modes[currentSizeMode];
          }}
          bundle.traces[2].visible = hullsVisible;

          // Sync Plotly updatemenu active index
          const dsKeys = Object.keys(DATASETS);
          const activeIdx = dsKeys.indexOf(datasetKey);
          const layoutCopy = Object.assign({{}}, graph.layout);
          if (layoutCopy.updatemenus && layoutCopy.updatemenus[0]) {{
            layoutCopy.updatemenus[0].active = activeIdx;
          }}

          await Plotly.react(graph, bundle.traces, layoutCopy);
          rebuildActiveCache();
          syncHudMetadata(ds);

          if (ds.notable && ds.notable.length > 0 && activeCatalog[ds.notable[0].id]) {{
            updateHud(activeCatalog[ds.notable[0].id], false);
            document.getElementById("galaxy-select").value = ds.notable[0].id;
          }}
        }} catch (err) {{
          console.error(err);
        }} finally {{
          if (loader) loader.style.display = "none";
        }}
        return;
      }}

      // Static Export Mode (or syncing HUD after Plotly native updatemenu click)
      currentDatasetKey = datasetKey;
      rebuildActiveCache();
      if (activeOriginalTrace && ds.size_modes && ds.size_modes[currentSizeMode]) {{
        activeOriginalTrace.size = ds.size_modes[currentSizeMode].slice();
      }}
      if (updatePlotly && graph && typeof Plotly !== 'undefined') {{
        const vis = ds.vis_mask.slice();
        vis[ds.mesh_trace] = hullsVisible;
        const dsKeys = Object.keys(DATASETS);
        const activeIdx = dsKeys.indexOf(datasetKey);
        Plotly.update(graph, {{ visible: vis }}, {{ "updatemenus[0].active": activeIdx }});
      }} else if (graph && !hullsVisible) {{
        Plotly.restyle(graph, {{ visible: false }}, [ds.mesh_trace]);
      }}
      if (activeOriginalTrace && graph && ds.size_modes && ds.size_modes[currentSizeMode]) {{
        filterRedshift("all");
      }}

      syncHudMetadata(ds);

      if (ds.notable && ds.notable.length > 0 && activeCatalog[ds.notable[0].id]) {{
        updateHud(activeCatalog[ds.notable[0].id], false);
        const sel = document.getElementById("galaxy-select");
        if (sel) sel.value = ds.notable[0].id;
      }}
    }}

    // Update Galaxy Inspector HUD
    function updateHud(g, moveReticle = true) {{
      if (!g) return;
      const ds = DATASETS[currentDatasetKey];
      const prefix = (ds && ds.prefix) ? ds.prefix : "GAL-";
      document.getElementById("hud-id").innerText = prefix + g.id;
      document.getElementById("hud-zbadge").innerText = "z = " + parseFloat(g.z).toFixed(3);
      document.getElementById("hud-z").innerText = "z = " + parseFloat(g.z).toFixed(3);
      document.getElementById("hud-lookback").innerText = parseFloat(g.lookback).toFixed(2) + " Gyr ago";
      document.getElementById("hud-dist").innerText = parseInt(String(g.dist_mpc).replace(/,/g, "")).toLocaleString() + " Mpc (" + parseFloat(g.dist_gly).toFixed(1) + " Gly)";
      document.getElementById("hud-age").innerText = parseFloat(g.age).toFixed(2) + " Gyr old";

      document.getElementById("hud-fwhm").innerText = parseFloat(g.fwhm).toFixed(1) + " px";
      document.getElementById("hud-phys").innerText = parseFloat(g.d_phys).toFixed(2) + " kpc";
      document.getElementById("hud-mag").innerText = parseFloat(g.mag).toFixed(2) + " AB mag";
      const prEl = document.getElementById("hud-pagerank");
      if (prEl) prEl.innerText = parseFloat(g.pagerank).toFixed(2) + "x avg";

      document.getElementById("hud-ellip").innerText = parseFloat(g.ellip).toFixed(3);
      document.getElementById("hud-theta").innerText = g.theta;
      document.getElementById("hud-ztype").innerText = g.z_type;
      document.getElementById("hud-coords").innerText = "RA " + parseFloat(g.ra).toFixed(4) + "°, Dec " + parseFloat(g.dec).toFixed(4) + "°";

      if (moveReticle) {{
        if (g.id !== lastReticleId) {{
          lastReticleId = g.id;
          if (reticleRaf) cancelAnimationFrame(reticleRaf);
          const ds = DATASETS[currentDatasetKey];
          if (ds) {{
            const rx = [g.vx], ry = [g.vy], rz = [g.vz], traceIdx = ds.reticle_trace;
            reticleRaf = requestAnimationFrame(() => {{
              reticleRaf = null;
              const graph = getGraph();
              if (graph && typeof Plotly !== 'undefined') {{
                Plotly.restyle(graph, {{ x: [rx], y: [ry], z: [rz] }}, [traceIdx]);
              }}
            }});
          }}
        }}
      }} else {{
        lastReticleId = g.id;
      }}
    }}

    function focusOnGalaxy(g) {{
      updateHud(g, true);
      const graph = getGraph();
      if (!graph || !graph.layout || !graph.layout.scene) return;

      const normX = g.vx * 0.001;
      const normY = g.vy * 0.001;
      const normZ = (g.vz / 1800.0) * 0.6;

      applyCamera({{
        center: {{ x: normX, y: normY, z: normZ }},
        eye: {{ x: normX + 0.6, y: normY - 0.6, z: normZ + 0.2 }}
      }});
      ["btn-earth", "btn-orbit", "btn-top"].forEach(b => {{
        const el = document.getElementById(b);
        if (el) el.classList.remove("active");
      }});
    }}

    function selectGalaxyById(id) {{
      if (activeCatalog[id]) {{
        focusOnGalaxy(activeCatalog[id]);
      }}
    }}

    // High-speed slice filter: filters points from WebGL vertex buffers while keeping opacity=1.0
    function filterRedshift(mode) {{
      const graph = getGraph();
      const ds = DATASETS[currentDatasetKey];
      if (!graph || !ds || !activeOriginalTrace) return;

      let zMin = 0.0, zMax = 99.0;
      if (mode === "nearby") {{ zMin = 0.0; zMax = 0.5; }}
      else if (mode === "intermediate") {{ zMin = 0.5; zMax = 1.5; }}
      else if (mode === "distant") {{ zMin = 1.5; zMax = 5.0; }}
      else if (mode === "cosmic_dawn") {{ zMin = 5.0; zMax = 99.0; }}

      const orig = activeOriginalTrace;
      if (mode === "all") {{
        Plotly.restyle(graph, {{
          x: [orig.x],
          y: [orig.y],
          z: [orig.z],
          "marker.color": [orig.color],
          "marker.size": [orig.size],
          customdata: [orig.customdata]
        }}, [ds.primary_trace]);
        return;
      }}

      const nx = [], ny = [], nz = [], nc = [], ns = [], ncd = [];
      for (let i = 0; i < orig.color.length; i++) {{
        const zv = orig.color[i];
        if (zv >= zMin && zv <= zMax) {{
          nx.push(orig.x[i]);
          ny.push(orig.y[i]);
          nz.push(orig.z[i]);
          nc.push(zv);
          ns.push(orig.size[i]);
          ncd.push(orig.customdata[i]);
        }}
      }}

      Plotly.restyle(graph, {{
        x: [nx],
        y: [ny],
        z: [nz],
        "marker.color": [nc],
        "marker.size": [ns],
        customdata: [ncd]
      }}, [ds.primary_trace]);
    }}

    // --- WASD 3D Fly Navigation Engine ---
    const FLY_BASE_SPEED = 0.55;
    const FLY_BOOST_MULT = 2.6;
    const FLY_KEY_MAP = {{
      KeyW: "fwd", ArrowUp: "fwd",
      KeyS: "back", ArrowDown: "back",
      KeyA: "left", ArrowLeft: "left",
      KeyD: "right", ArrowRight: "right",
      KeyE: "up",
      KeyQ: "down"
    }};
    const activeFlyKeys = new Map();
    let flyShiftHeld = false;
    let flyRaf = null;
    let flyLastTime = 0;
    let flySaveTimer = null;

    function vSub(a, b) {{ return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }}
    function vAdd(a, b) {{ return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }}
    function vScale(a, s) {{ return [a[0] * s, a[1] * s, a[2] * s]; }}
    function vCross(a, b) {{
      return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
      ];
    }}
    function vNorm(a, fallback) {{
      const len = Math.hypot(a[0], a[1], a[2]);
      return len > 1e-8 ? [a[0] / len, a[1] / len, a[2] / len] : fallback;
    }}

    function keyToFlyAction(e) {{
      if (e.code && FLY_KEY_MAP[e.code]) return FLY_KEY_MAP[e.code];
      const k = (e.key || "").toLowerCase();
      if (k === "w" || e.key === "ArrowUp") return "fwd";
      if (k === "s" || e.key === "ArrowDown") return "back";
      if (k === "a" || e.key === "ArrowLeft") return "left";
      if (k === "d" || e.key === "ArrowRight") return "right";
      if (k === "e") return "up";
      if (k === "q") return "down";
      return null;
    }}

    function updateFlyHud() {{
      const hud = document.getElementById("fly-hud");
      const status = document.getElementById("fly-status");
      if (!hud || !status) return;
      const flying = activeFlyKeys.size > 0;
      hud.classList.toggle("active", flying);
      if (flying) {{
        status.innerText = flyShiftHeld ? "Boosting..." : "Flying";
      }} else {{
        status.innerHTML = "<kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> Fly";
      }}
    }}

    function scheduleFlyLayoutSave() {{
      if (flySaveTimer) clearTimeout(flySaveTimer);
      flySaveTimer = setTimeout(() => {{
        flySaveTimer = null;
        const graph = getGraph();
        const sc = graph && graph._fullLayout && graph._fullLayout.scene && graph._fullLayout.scene._scene;
        if (sc && typeof sc.saveLayout === "function" && graph.layout) {{
          sc.saveLayout(graph.layout);
        }}
      }}, 80);
    }}

    function stopFlyLoop() {{
      const hadKeys = activeFlyKeys.size > 0 || flyShiftHeld;
      activeFlyKeys.clear();
      flyShiftHeld = false;
      if (flyRaf) {{
        cancelAnimationFrame(flyRaf);
        flyRaf = null;
      }}
      flyLastTime = 0;
      updateFlyHud();
      if (hadKeys) scheduleFlyLayoutSave();
    }}

    function stepFlyLoop(now) {{
      if (activeFlyKeys.size === 0) {{
        flyRaf = null;
        flyLastTime = 0;
        updateFlyHud();
        scheduleFlyLayoutSave();
        return;
      }}

      const dt = flyLastTime ? Math.min((now - flyLastTime) / 1000.0, 0.05) : (1 / 60);
      flyLastTime = now;

      const graph = getGraph();
      const sc = graph && graph._fullLayout && graph._fullLayout.scene && graph._fullLayout.scene._scene;
      if (sc && sc.camera && typeof sc.getCamera === "function") {{
        const cam = sc.getCamera();
        const eye = [cam.eye.x, cam.eye.y, cam.eye.z];
        const center = [cam.center.x, cam.center.y, cam.center.z];
        const upRaw = [cam.up.x, cam.up.y, cam.up.z];

        const forward = vNorm(vSub(center, eye), [0, 0, 1]);
        let rightRaw = vCross(forward, upRaw);
        if (Math.hypot(rightRaw[0], rightRaw[1], rightRaw[2]) < 1e-6) {{
          rightRaw = vCross(forward, [0, 1, 0]);
        }}
        const right = vNorm(rightRaw, [1, 0, 0]);
        const camUp = vNorm(vCross(right, forward), [0, 1, 0]);

        const dirs = new Set(activeFlyKeys.values());
        let move = [0, 0, 0];
        if (dirs.has("fwd")) move = vAdd(move, forward);
        if (dirs.has("back")) move = vSub(move, forward);
        if (dirs.has("right")) move = vAdd(move, right);
        if (dirs.has("left")) move = vSub(move, right);
        if (dirs.has("up")) move = vAdd(move, camUp);
        if (dirs.has("down")) move = vSub(move, camUp);

        const mag = Math.hypot(move[0], move[1], move[2]);
        if (mag > 1e-6) {{
          const dir = vScale(move, 1.0 / mag);
          const speed = FLY_BASE_SPEED * (flyShiftHeld ? FLY_BOOST_MULT : 1.0);
          const delta = vScale(dir, speed * dt);
          sc.camera.lookAt(vAdd(eye, delta), vAdd(center, delta), upRaw);
        }}
      }}

      flyRaf = requestAnimationFrame(stepFlyLoop);
    }}

    function initFlyControls() {{
      // Blur selects/buttons after interaction so WASD immediately flies through 3D space
      document.querySelectorAll("select").forEach(el => {{
        el.addEventListener("change", () => el.blur());
      }});
      document.querySelectorAll("button.btn").forEach(el => {{
        el.addEventListener("click", () => el.blur());
      }});

      window.addEventListener("keydown", function(e) {{
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        const active = document.activeElement;
        if (active) {{
          const tag = active.tagName;
          if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || active.isContentEditable) {{
            return;
          }}
        }}

        if (e.key === "Shift") {{
          flyShiftHeld = true;
          updateFlyHud();
          return;
        }}

        const action = keyToFlyAction(e);
        if (!action) return;

        e.preventDefault();
        flyShiftHeld = !!e.shiftKey;
        const token = e.code || e.key.toLowerCase();
        if (!activeFlyKeys.has(token)) {{
          activeFlyKeys.set(token, action);
          updateCamBtn("");
        }}
        updateFlyHud();
        if (!flyRaf) {{
          flyLastTime = 0;
          flyRaf = requestAnimationFrame(stepFlyLoop);
        }}
      }});

      window.addEventListener("keyup", function(e) {{
        if (e.key === "Shift") {{
          flyShiftHeld = false;
          updateFlyHud();
          return;
        }}
        const action = keyToFlyAction(e);
        if (!action) return;
        flyShiftHeld = !!e.shiftKey;
        const token = e.code || e.key.toLowerCase();
        activeFlyKeys.delete(token);
        updateFlyHud();
      }});

      window.addEventListener("blur", stopFlyLoop);
      document.addEventListener("visibilitychange", () => {{
        if (document.hidden) stopFlyLoop();
      }});
    }}

    function initApp() {{
      const graph = getGraph();
      if (!graph || !graph.on || !graph.data || graph.data.length === 0) {{
        setTimeout(initApp, 100);
        return;
      }}

      // Populate initial lookup catalog & HUD without redundant Plotly.restyle
      rebuildActiveCache();
      const ds = DATASETS[currentDatasetKey];
      syncHudMetadata(ds);
      if (ds.notable && ds.notable.length > 0 && activeCatalog[ds.notable[0].id]) {{
        updateHud(activeCatalog[ds.notable[0].id], false);
        const sel = document.getElementById("galaxy-select");
        if (sel) sel.value = ds.notable[0].id;
      }}

      function commitGalaxySelection(id) {{
        if (!id || !activeCatalog[id]) return;
        updateHud(activeCatalog[id], true);
        const sel = document.getElementById("galaxy-select");
        if (sel) sel.value = id;
      }}

      // Click vs. drag guard: Plotly gl3d emits plotly_click during mousedown (even as a drag begins).
      // Never call Plotly.restyle inside plotly_click; wait for mouseup to confirm pointer didn't drag.
      graph.on("plotly_click", function(data) {{
        if (!data || !data.points || data.points.length === 0) return;
        const pt = data.points[0];
        if (!pt.customdata) return;
        const id = pt.customdata[0];

        if (pointerDownPos !== null) {{
          pendingClickId = id;
        }} else if (performance.now() <= lastClickWindowUntil) {{
          lastClickWindowUntil = 0;
          commitGalaxySelection(id);
        }}
      }});

      const wrapper = document.getElementById("canvas-wrapper");
      if (wrapper) {{
        wrapper.addEventListener("mousedown", function(e) {{
          if (e.button !== 0) return;
          pointerDownPos = {{ x: e.clientX, y: e.clientY }};
          pendingClickId = null;
          lastClickWindowUntil = 0;
        }}, true);

        wrapper.addEventListener("mouseup", function(e) {{
          if (e.button !== 0 || !pointerDownPos) return;
          const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
          pointerDownPos = null;
          const id = pendingClickId;
          pendingClickId = null;
          if (dist < 6) {{
            if (id) {{
              commitGalaxySelection(id);
            }} else {{
              // Quick tap: allow a brief window if Plotly emits plotly_click on the next frame
              lastClickWindowUntil = performance.now() + 250;
            }}
          }}
        }}, true);

        wrapper.addEventListener("mouseleave", function() {{
          pointerDownPos = null;
          pendingClickId = null;
          lastClickWindowUntil = 0;
        }}, true);
      }}

      // Plotly native updatemenus dropdown listener (Server Mode uses method='skip')
      graph.on("plotly_buttonclicked", function(ev) {{
        if (SERVER_MODE && ev && ev.button && ev.button.args && ev.button.args[0] && ev.button.args[0].dataset) {{
          switchDataset(ev.button.args[0].dataset, true);
        }}
      }});

      // Plotly native updatemenus dropdown listener (Static Export Mode uses method='update')
      graph.on("plotly_restyle", function() {{
        if (SERVER_MODE) return;
        for (const [key, item] of Object.entries(DATASETS)) {{
          const trace = graph.data[item.primary_trace];
          if (trace && (trace.visible === true || trace.visible === undefined)) {{
            if (currentDatasetKey !== key) {{
              switchDataset(key, false);
            }}
            break;
          }}
        }}
      }});

      initFlyControls();
    }}

    window.addEventListener("DOMContentLoaded", initApp);
  </script>
</body>
</html>
"""

    if out_html:
        with open(out_html, mode="w", encoding="utf-8") as f:
            f.write(html_template)

        file_size_kb = os.path.getsize(out_html) / 1024.0
        print(f"\n[✓] Successfully exported 3D WebGL navigator:")
        print(f"    Path: {os.path.abspath(out_html)}")
        print(f"    Size: {file_size_kb:,.1f} KB")
        print("=" * 72)

    return html_template


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build Multi-Dataset 3D Galaxy Navigator"
    )
    parser.add_argument(
        "--out", type=str, default="index.html", help="Path to output HTML file"
    )
    parser.add_argument(
        "--dataset", type=str, default=None, help="Specific dataset ID to default to"
    )
    args = parser.parse_args()

    out_file = args.out
    if not os.path.isabs(out_file):
        out_file = os.path.join(SCRIPT_DIR, out_file)

    build_navigator(
        out_html=out_file, default_dataset_id=args.dataset, server_mode=False
    )
