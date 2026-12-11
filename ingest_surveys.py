#!/usr/bin/env python3
"""
Project 2: Multi-Survey Astronomical Ingestion Pipeline
Course: CEG6500 Computer Graphics & Computer Vision
Author: Xavier Wattermann

Uniformly converts NASA/STScI MAST High-Level Science Products (HLSP) from:
  1. JWST JADES (DR2 GOODS-S Deep & DR3 GOODS-N NIRCam + NIRSpec)
  2. HST CANDELS (GOODS-N, UDS, COSMOS, GOODS-S, EGS)

into curated, high-confidence 3D WebGL-ready CSV catalogs inside datasets/,
using Planck 2018 Lambda-CDM cosmology.
"""

import csv
import math
import os
import re
import sys
import numpy as np
from scipy.spatial import KDTree

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(SCRIPT_DIR, "datasets")

# Planck 2018 Lambda-CDM Cosmological Constants
C_KM_S = 299792.458
H0 = 67.4
OMEGA_M = 0.315
OMEGA_LAMBDA = 0.685
UNIVERSE_AGE_NOW = 13.79
HUBBLE_TIME_GYR = 14.509
ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)

OUTPUT_COLS = [
    "id", "ra", "dec", "z", "z_type",
    "dist_mpc", "dist_gly", "lookback_gyr", "universe_age_gyr",
    "mag_f775w", "fwhm_px", "ellipticity", "theta_deg",
    "d_phys_kpc", "epoch",
]


def comoving_distance_mpc(z, steps=120):
    if z <= 0.0:
        return 0.0
    dz = z / steps
    zp = (np.arange(steps) + 0.5) * dz
    return float((C_KM_S / H0) * np.sum(dz / np.sqrt(OMEGA_M * (1.0 + zp) ** 3 + OMEGA_LAMBDA)))


def lookback_time_gyr(z, steps=120):
    if z <= 0.0:
        return 0.0
    dz = z / steps
    zp = (np.arange(steps) + 0.5) * dz
    return float(HUBBLE_TIME_GYR * np.sum(dz / ((1.0 + zp) * np.sqrt(OMEGA_M * (1.0 + zp) ** 3 + OMEGA_LAMBDA))))


def classify_epoch(z):
    if z < 0.4:
        return "Nearby Universe"
    elif z < 0.8:
        return "Intermediate Era"
    elif z <= 1.6:
        return "Cosmic Noon Peak"
    elif z <= 3.5:
        return "Turbulent Proto-Disks"
    elif z <= 5.0:
        return "Early Primeval"
    elif z <= 8.0:
        return "Epoch of Reionization"
    else:
        return "Cosmic Dawn (JWST)"


def make_cosmology_record(
    gid, ra, dec, z, z_type, mag, fwhm_arcsec, ellip, pa, pixel_scale_arcsec=0.030
):
    dc = comoving_distance_mpc(z)
    da = dc / (1.0 + z)
    tl = lookback_time_gyr(z)
    age = max(0.05, UNIVERSE_AGE_NOW - tl)
    d_phys = fwhm_arcsec * ARCSEC_TO_RAD * da * 1000.0
    return {
        "id": str(gid),
        "ra": round(ra, 6),
        "dec": round(dec, 6),
        "z": round(z, 3),
        "z_type": z_type,
        "dist_mpc": round(dc, 1),
        "dist_gly": round(dc * 0.00326156, 2),
        "lookback_gyr": round(tl, 2),
        "universe_age_gyr": round(age, 2),
        "mag_f775w": round(mag, 2),
        "fwhm_px": round(fwhm_arcsec / pixel_scale_arcsec, 2),
        "ellipticity": round(ellip, 3),
        "theta_deg": round(pa, 1),
        "d_phys_kpc": round(d_phys, 2),
        "epoch": classify_epoch(z),
    }


def write_curated_csv(records, out_csv, max_galaxies=3000, highz_cutoff=5.5, highz_cap=350):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    spec_recs = [r for r in records if r["z_type"] == "Spectroscopic"]
    spec_recs.sort(key=lambda r: r["mag_f775w"])

    phot_recs = [r for r in records if r["z_type"] != "Spectroscopic"]
    highz_phot = sorted([r for r in phot_recs if r["z"] >= highz_cutoff], key=lambda r: r["mag_f775w"])[:highz_cap]
    remaining_phot = sorted([r for r in phot_recs if r["z"] < highz_cutoff], key=lambda r: r["mag_f775w"])

    curated = spec_recs[:max_galaxies]
    slots = max(0, max_galaxies - len(curated))
    if slots > 0:
        curated.extend(highz_phot[:slots])
        slots = max(0, max_galaxies - len(curated))
    if slots > 0:
        curated.extend(remaining_phot[:slots])

    with open(out_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLS)
        writer.writeheader()
        writer.writerows(curated)

    zs = [r["z"] for r in curated]
    n_spec = sum(1 for r in curated if r["z_type"] == "Spectroscopic")
    print(f"[✓] Wrote {len(curated):,} galaxies -> {out_csv} (Spec: {n_spec:,}, z: {min(zs):.3f}..{max(zs):.3f})")


# -----------------------------------------------------------------------------
# Pure-NumPy FITS BINTABLE Reader (supports TZERO unsigned shifts)
# -----------------------------------------------------------------------------
def read_fits_bintable(path, target_exts=None):
    tables = {}
    with open(path, "rb") as f:
        while True:
            cards = []
            while True:
                b = f.read(2880)
                if not b or len(b) < 2880:
                    return tables
                for i in range(0, 2880, 80):
                    cards.append(b[i : i + 80].decode("ascii", errors="ignore"))
                if any(c.strip() == "END" for c in cards[-36:]):
                    break
            meta = {}
            for c in cards:
                if "=" in c[:10]:
                    k = c[:8].strip()
                    v = c[10:].split("/")[0].strip().strip("'").strip()
                    meta[k] = v
            naxis = int(meta.get("NAXIS", 0))
            if naxis == 0:
                continue
            naxis1 = int(meta.get("NAXIS1", 0))
            naxis2 = int(meta.get("NAXIS2", 0))
            pcount = int(meta.get("PCOUNT", 0))
            gcount = int(meta.get("GCOUNT", 1))
            bitpix = abs(int(meta.get("BITPIX", 8)))
            if meta.get("XTENSION") == "BINTABLE":
                dbytes = naxis1 * naxis2 * gcount + pcount
            else:
                ne = int(np.prod([int(meta.get(f"NAXIS{ax}", 1)) for ax in range(1, naxis + 1)]))
                dbytes = (bitpix // 8) * ne
            pbytes = ((dbytes + 2879) // 2880) * 2880
            extname = meta.get("EXTNAME", f"EXT_{len(tables)}")

            if meta.get("XTENSION") == "BINTABLE" and (target_exts is None or extname in target_exts):
                raw = f.read(dbytes)
                if pbytes > dbytes:
                    f.seek(pbytes - dbytes, 1)
                tfields = int(meta.get("TFIELDS", 0))
                dt_fields = []
                tzeros = {}
                fits_map = {"L": "?", "B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8"}
                for idx in range(1, tfields + 1):
                    cname = meta.get(f"TTYPE{idx}", f"COL{idx}")
                    tform = meta.get(f"TFORM{idx}", "A")
                    if f"TZERO{idx}" in meta:
                        tzeros[cname] = float(meta[f"TZERO{idx}"])
                    rep_str = "".join(ch for ch in tform if ch.isdigit())
                    tchar = next(ch for ch in tform if not ch.isdigit())
                    rep = int(rep_str) if rep_str else 1
                    if tchar == "A":
                        dt_fields.append((cname, f"S{rep}"))
                    else:
                        dt_fields.append((cname, fits_map[tchar]) if rep == 1 else (cname, fits_map[tchar], (rep,)))
                arr = np.frombuffer(raw[: naxis1 * naxis2], dtype=np.dtype(dt_fields, align=False), count=naxis2)
                tables[extname] = (arr, tzeros)
            else:
                f.seek(pbytes, 1)


# -----------------------------------------------------------------------------
# JWST JADES Ingestion
# -----------------------------------------------------------------------------
def ingest_jades(phot_fits, spec_fits, out_csv, label="JADES", max_galaxies=3000):
    print(f"\n[*] Processing JWST {label} from {phot_fits}...")
    spec_arr = None
    if spec_fits and os.path.exists(spec_fits):
        spec_arr, _ = list(read_fits_bintable(spec_fits).values())[0]

    t = read_fits_bintable(phot_fits, {"FLAG", "SIZE", "KRON", "PHOTOZ"})
    flag_t, flag_tz = t["FLAG"]
    size_t, _ = t["SIZE"]
    kron_t, _ = t["KRON"]
    pz_t, _ = t["PHOTOZ"]

    spec_by_row = {}
    if spec_arr is not None:
        tree = KDTree(np.column_stack([flag_t["RA"], flag_t["DEC"]]))
        spec_pts = np.column_stack([spec_arr["RA_TARG"], spec_arr["Dec_TARG"]])
        dists, idxs = tree.query(spec_pts)
        for s_i, (d, p_i) in enumerate(zip(dists, idxs)):
            if d < (0.35 / 3600.0):
                zs = float(spec_arr["z_Spec"][s_i])
                flg = spec_arr["z_Spec_flag"][s_i].decode("ascii", errors="ignore").strip()
                if 0.01 < zs < 16.0 and flg in ("A", "B", "C"):
                    if p_i not in spec_by_row or flg == "A":
                        spec_by_row[int(p_i)] = zs

    # Detect available photometry & photo-z column names across JADES releases
    kron_col = "F200W_KRON" if "F200W_KRON" in kron_t.dtype.names else "F277W_KRON"
    pz_col = "EAZY_z_a" if "EAZY_z_a" in pz_t.dtype.names else "EAZY_z_peak"
    id_offset = int(flag_tz.get("ID", 0))

    records = []
    for i in range(len(flag_t)):
        if int(flag_t["FLAG_ST"][i]) != 0 or float(flag_t["FLAG_BS"][i]) > 0:
            continue
        gid = int(flag_t["ID"][i]) + id_offset
        ra, dec = float(flag_t["RA"][i]), float(flag_t["DEC"][i])
        flux = float(kron_t[kron_col][i])
        if not np.isfinite(flux) or flux <= 0.1:
            continue
        mag = -2.5 * math.log10(flux) + 31.4  # nJy -> AB mag
        if mag < 15.0 or mag > 31.5:
            continue

        if i in spec_by_row:
            z, z_type = spec_by_row[i], "Spectroscopic"
        else:
            z = float(pz_t[pz_col][i])
            nfilt = float(pz_t["EAZY_nfilt"][i]) if "EAZY_nfilt" in pz_t.dtype.names else 6.0
            if not np.isfinite(z) or z < 0.02 or z > 15.5 or nfilt < 5:
                continue
            z_type = "Photometric"

        fwhm_arcsec = float(size_t["FWHM"][i])
        if not np.isfinite(fwhm_arcsec) or fwhm_arcsec <= 0.01:
            continue

        a_arc, b_arc = float(size_t["A"][i]), float(size_t["B"][i])
        ellip = max(0.0, min(0.95, 1.0 - (b_arc / a_arc))) if a_arc > 0 and b_arc >= 0 else 0.3
        pa = float(size_t["PA"][i])
        if not np.isfinite(pa):
            pa = 45.0

        records.append(
            make_cosmology_record(
                gid, ra, dec, z, z_type, mag, fwhm_arcsec, ellip, pa, pixel_scale_arcsec=0.030
            )
        )

    write_curated_csv(records, out_csv, max_galaxies=max_galaxies, highz_cutoff=6.0, highz_cap=350)


# -----------------------------------------------------------------------------
# CANDELS Multi-Field Ingestion
# -----------------------------------------------------------------------------
def parse_candels_col_map(path):
    cols = []
    with open(path, mode="r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if not s.startswith("#"):
                break
            m = re.match(r"^#\s*(\d+)\s+(\S+)", s)
            if m:
                cols.append((int(m.group(1)), m.group(2)))
            elif s.startswith("# ID "):
                toks = s.lstrip("#").split()
                return {t: i for i, t in enumerate(toks)}
    if not cols:
        return {}
    base = cols[0][0]
    return {name: idx - base for idx, name in cols}


def read_ascii_rows(path):
    rows = []
    with open(path, mode="r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            rows.append(s.split())
    return rows


def ingest_candels_field(field_name, z_path, phot_path, sext_path, out_csv, max_galaxies=3000):
    print(f"\n[*] Processing CANDELS {field_name.upper()}...")
    pmap = parse_candels_col_map(phot_path)
    smap = parse_candels_col_map(sext_path)

    z_rows = read_ascii_rows(z_path)
    p_rows = read_ascii_rows(phot_path)
    s_rows = read_ascii_rows(sext_path)

    # Locate photometry indices
    flag_idx = pmap.get("FLAGS", pmap.get("Flag"))
    star_idx = pmap.get("CLASS_STAR")
    f160_idx = pmap.get("WFC3_F160W_FLUX", pmap.get("Flux_F160W_hst"))

    # Locate morphology indices
    a_idx = smap.get("A_IMAGE", smap.get("a_image"))
    b_idx = smap.get("B_IMAGE", smap.get("b_image"))
    theta_idx = smap.get("THETA_IMAGE", smap.get("theta_image"))
    fwhm_idx = smap.get("FWHM_IMAGE_F160W", smap.get("fwhm_image_f160w"))
    fr50_idx = smap.get("FLUX_RADIUS_2_F160W", smap.get("flux_radius2_f160w"))

    # Build z lookup by ID (handles slight row differences like GOODS-N 35451 vs 35445)
    z_by_id = {}
    for zr in z_rows:
        z_by_id[zr[1]] = zr

    records = []
    for idx, pr in enumerate(p_rows):
        gid = pr[0]
        zr = z_by_id.get(gid)
        if zr is None or idx >= len(s_rows):
            continue
        sr = s_rows[idx]

        # Quality & star filters
        if flag_idx is not None:
            try:
                if int(float(pr[flag_idx])) > 2:
                    continue
            except ValueError:
                pass
        if star_idx is not None:
            try:
                if float(pr[star_idx]) > 0.85:
                    continue
            except ValueError:
                pass

        try:
            ra = float(zr[2])
            dec = float(zr[3])
            z_best = float(zr[4])
            z_type_code = zr[5].lower()
            z_spec = float(zr[6])
            flux_ujy = float(pr[f160_idx])
        except (ValueError, IndexError):
            continue

        if flux_ujy <= 0.02 or z_best <= 0.02 or z_best > 10.0:
            continue

        mag = -2.5 * math.log10(flux_ujy) + 23.90  # microJy -> AB mag
        if mag < 14.0 or mag > 29.0:
            continue

        if 0.01 < z_spec < 10.0 or z_type_code == "s":
            z = z_spec if 0.01 < z_spec < 10.0 else z_best
            z_type = "Spectroscopic"
        else:
            z = z_best
            z_type = "Photometric"

        # CANDELS WFC3 drizzled pixel scale is 0.060 arcsec/pixel
        try:
            fwhm_candels_px = float(sr[fwhm_idx])
            if fwhm_candels_px <= 0.5 or fwhm_candels_px > 400:
                fr50 = float(sr[fr50_idx])
                fwhm_candels_px = fr50 * 2.0 if 0.5 < fr50 < 200 else 0.0
            if fwhm_candels_px <= 0.5:
                continue
        except (ValueError, IndexError, TypeError):
            continue

        fwhm_arcsec = fwhm_candels_px * 0.060

        try:
            a_val = float(sr[a_idx])
            b_val = float(sr[b_idx])
            ellip = max(0.0, min(0.95, 1.0 - (b_val / a_val))) if a_val > 0 and b_val >= 0 else 0.3
            pa = float(sr[theta_idx])
            if not math.isfinite(pa):
                pa = 45.0
        except (ValueError, IndexError, TypeError):
            ellip, pa = 0.3, 45.0

        records.append(
            make_cosmology_record(
                gid, ra, dec, z, z_type, mag, fwhm_arcsec, ellip, pa, pixel_scale_arcsec=0.060
            )
        )

    write_curated_csv(records, out_csv, max_galaxies=max_galaxies, highz_cutoff=4.0, highz_cap=250)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "candels"
    if mode == "jades_gs":
        ingest_jades(
            "/tmp/jades_gs_phot.fits",
            "/tmp/jades_gs_nirspec.fits",
            os.path.join(DATASETS_DIR, "jwst_jades_goodss.csv"),
            label="JADES DR2 GOODS-S Deep",
        )
    elif mode == "jades_gn":
        ingest_jades(
            "/tmp/jades_gn_phot.fits",
            "/tmp/jades_gn_nirspec.fits",
            os.path.join(DATASETS_DIR, "jwst_jades_goodsn.csv"),
            label="JADES DR3 GOODS-N",
        )
    elif mode == "candels":
        fields = ["goodsn", "uds", "cosmos", "goodss", "egs"]
        for fld in fields:
            ingest_candels_field(
                fld,
                f"/tmp/candels/{fld}_z.txt",
                f"/tmp/candels/{fld}_phot.txt",
                f"/tmp/candels/{fld}_sext.txt",
                os.path.join(DATASETS_DIR, f"candels_{fld}.csv"),
            )
