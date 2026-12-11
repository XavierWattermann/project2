#!/usr/bin/env python3
"""
Project 2:
Course: CEG6500 Computer Graphics
Author: Xavier Wattermann
"""

import argparse
import csv
import json
import math
import os
import re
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

    todo -- add source in document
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


def discover_datasets(base_dir=None):
    """
    Auto-discovers available galaxy datasets in datasets/ (or root fallbacks)
    and assigns survey display names, prefixes, and descriptions.

    TOOD: this should be in it's own function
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


# Galaxy Extraction Helper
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


def process_dataset(ds):
    """
    Loads a single dataset CSV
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


# Scene Layout Builder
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
def _load_project_asset(filename):
    """Read a UTF-8 asset file from the 'plotly files' template directory."""
    asset_path = os.path.join(SCRIPT_DIR, "plotly files", filename)
    with open(asset_path, mode="r", encoding="utf-8") as f:
        return f.read()


def _render_navigator_html(replacements):
    """Render navigator.html with single-pass token substitution."""
    template = _load_project_asset("navigator.html")
    pattern = re.compile("|".join(re.escape(k) for k in replacements))
    return pattern.sub(lambda match: replacements[match.group(0)], template)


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

    navigator_js = _load_project_asset("navigator.js")
    html_template = _render_navigator_html(
        {
            "{{__DATASET_OPTIONS_HTML__}}": dataset_options_html,
            "{{__PLOT_DIV__}}": plot_div,
            "{{__INITIAL_SHORT_NAME__}}": initial_meta["short_name"],
            "{{__INITIAL_TOTAL__}}": f"{initial_meta['total']:,}",
            "{{__SERVER_MODE__}}": "true" if server_mode else "false",
            "{{__DATASET_JSON__}}": dataset_json,
            "{{__INITIAL_DS_ID__}}": initial_ds_id,
            "{{__NAVIGATOR_JS__}}": navigator_js,
        }
    )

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
