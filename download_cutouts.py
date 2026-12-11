#!/usr/bin/env python3
"""
DeepShift: Phase 2.1 - Hubble & JWST Galaxy Cutout Downloader
Course: CEG6500 Computer Graphics & Computer Vision
Author: Xavier Wattermann

This script:
1. Reads our curated Phase 1 dataset (hudf_processed.csv).
2. Selects 12 representative galaxies (2 per cosmic epoch), prioritizing
   well-resolved, bright galaxies across 13 billion years of cosmic history
   (including our thesis-proving nearby vs. distant size comparison trio).
3. Queries the CDS MocServer API at the HUDF sky coordinates to automatically
   discover live NASA/ESA Hubble (HST) and James Webb (JWST) HiPS surveys
   covering the Hubble Ultra Deep Field (RA=53.1625, Dec=-27.7914).
4. Downloads crisp 128x128 PNG space-telescope cutouts via CDS HiPS2FITS
   (with DESI Legacy Survey fallback if needed).
5. Verifies each cutout is non-blank and writes cutouts/manifest.json with
   exact angular pixel scales and NASA catalog ground-truth values.
"""

import csv
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from io import BytesIO
from PIL import Image, ImageStat

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
CUTOUT_SIZE_PX = 128

# Curated showcase galaxy IDs (2 per cosmic epoch from hudf_processed.csv)
# Chosen for strong signal-to-noise and clear morphological evolution across z:
SHOWCASE_GALAXIES = [
    # Nearby Universe (z < 0.4)
    ("20253", 6.0),   # z=0.081, FWHM=95.9px, D=4.56 kpc  (Thesis comparison #1)
    ("21129", 5.5),   # z=0.151, FWHM=70.4px, D=5.75 kpc  (Tilted nearby disk)
    # Intermediate Era (0.4 <= z < 0.8)
    ("24587", 6.0),   # z=0.622, FWHM=86.6px, D=18.22 kpc (Thesis comparison #2)
    ("20388", 4.0),   # z=0.458, FWHM=8.1px,  D=1.46 kpc  (Compact core)
    # Cosmic Noon Peak (0.8 <= z <= 1.6)
    ("54454", 7.0),   # z=1.088, FWHM=160.3px, D=40.37 kpc (Giant Cosmic Noon disk)
    ("20215", 4.0),   # z=0.980, FWHM=7.1px,  D=1.74 kpc  (Compact starburst)
    # Turbulent Proto-Disks (1.6 < z <= 3.5)
    ("33821", 5.5),   # z=1.765, FWHM=84.7px, D=22.04 kpc (Thesis comparison #3)
    ("2550",  6.0),   # z=1.996, FWHM=112.8px, D=29.04 kpc (Clumpy proto-disk)
    # Early Primeval (3.5 < z <= 5.0)
    ("214",   3.5),   # z=3.671, FWHM=13.5px, D=2.97 kpc  (Elongated early galaxy)
    ("7843",  3.5),   # z=3.594, FWHM=9.1px,  D=2.01 kpc  (Primeval clump)
    # Epoch of Reionization (z > 5.0)
    ("10600", 4.0),   # z=5.168, FWHM=39.2px, D=7.43 kpc  (High-z elongated system)
    ("2353",  3.5),   # z=5.828, FWHM=6.7px,  D=1.18 kpc  (Infant galaxy <1 Gyr after Big Bang)
]

MOCSERVER_URL = "https://alasky.cds.unistra.fr/MocServer/query"
HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
USER_AGENT = "DeepShift-CEG6500-AcademicProject/1.0"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def fetch_url(url, timeout=25):
    """Perform an HTTP GET request with a clean User-Agent."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def is_valid_image(img_bytes):
    """Verify bytes decode to a real image with non-trivial pixel variance."""
    try:
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        if img.size != (CUTOUT_SIZE_PX, CUTOUT_SIZE_PX):
            img = img.resize((CUTOUT_SIZE_PX, CUTOUT_SIZE_PX), Image.Resampling.BICUBIC)
        stat = ImageStat.Stat(img.convert("L"))
        if stat.stddev[0] < 1.5:
            return None
        return img
    except Exception:
        return None


def discover_space_telescope_hips(ra, dec):
    """Query CDS MocServer for live HST/JWST HiPS image surveys covering (ra, dec)."""
    params = urllib.parse.urlencode({
        "RA": f"{ra:.4f}",
        "DEC": f"{dec:.4f}",
        "SR": "0.02",
        "get": "record",
        "fields": "ID,obs_title,hips_service_url,dataproduct_type",
        "fmt": "json",
    })
    url = f"{MOCSERVER_URL}?{params}"
    try:
        raw = fetch_url(url, timeout=20).decode("utf-8", errors="ignore")
        records = json.loads(raw)
    except Exception as exc:
        print(f"      ! MocServer query failed ({exc})")
        return []

    ids = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        if rec.get("dataproduct_type") != "image":
            continue
        hips_id = rec.get("ID")
        if hips_id:
            ids.append(hips_id)

    # Rank discovered HiPS IDs: prefer HUDF / XDF / JADES / JWST / HST color mosaics first
    def priority_score(hips_id):
        u = hips_id.upper()
        is_color = any(k in u for k in ("COLOR", "RGB"))
        if "HUDF" in u or "XDF" in u or "UDF" in u:
            return (0 if is_color else 1, hips_id)
        if "JADES" in u or "JWST" in u:
            return (2 if is_color else 3, hips_id)
        if "GOODS" in u and ("HST" in u or "ACS" in u or "WFC3" in u):
            return (4 if is_color else 5, hips_id)
        if "HST" in u or "HLA" in u or "HUBBLE" in u:
            return (6 if is_color else 7, hips_id)
        return (99, hips_id)

    space_ids = [
        hid for hid in ids
        if any(k in hid.upper() for k in ("HUDF", "XDF", "UDF", "JADES", "JWST", "HST", "HLA", "HUBBLE", "GOODS"))
    ]
    space_ids.sort(key=priority_score)
    return space_ids


def fetch_hips_cutout(hips_id, ra, dec, fov_arcsec):
    """Query CDS HiPS2FITS for a centered RGB PNG cutout."""
    fov_deg = fov_arcsec / 3600.0
    params = urllib.parse.urlencode({
        "hips": hips_id,
        "ra": f"{ra:.6f}",
        "dec": f"{dec:.6f}",
        "fov": f"{fov_deg:.6f}",
        "width": CUTOUT_SIZE_PX,
        "height": CUTOUT_SIZE_PX,
        "projection": "TAN",
        "format": "png",
    })
    url = f"{HIPS2FITS_URL}?{params}"
    data = fetch_url(url, timeout=25)
    return is_valid_image(data), url


def fetch_legacy_survey_cutout(ra, dec, fov_arcsec):
    """Fallback: query DESI Legacy Survey cutout service directly."""
    pixscale = max(0.06, fov_arcsec / CUTOUT_SIZE_PX)
    url = (
        f"https://www.legacysurvey.org/viewer/cutout.jpg"
        f"?ra={ra:.6f}&dec={dec:.6f}&layer=ls-dr10"
        f"&pixscale={pixscale:.4f}&size={CUTOUT_SIZE_PX}"
    )
    data = fetch_url(url, timeout=20)
    return is_valid_image(data), url


def probe_best_survey(sample_ra, sample_dec):
    """Discover and verify the sharpest live space-telescope survey at HUDF."""
    print("[1/3] Querying CDS MocServer for live Hubble (HST) & JWST surveys at HUDF...")
    candidates = discover_space_telescope_hips(sample_ra, sample_dec)

    if candidates:
        print(f"      Found {len(candidates)} space-telescope HiPS layers covering HUDF:")
        for c in candidates[:10]:
            print(f"        • {c}")

    for hips_id in candidates[:12]:
        try:
            img, _ = fetch_hips_cutout(hips_id, sample_ra, sample_dec, 6.0)
            if img is not None:
                print(f"      ✓ Selected primary space-telescope survey: {hips_id}")
                return hips_id, candidates
            else:
                print(f"      - {hips_id}: blank tile, trying next...")
        except Exception as exc:
            print(f"      - {hips_id}: unavailable ({exc}), trying next...")

    print("      ! No space-telescope HiPS returned valid imagery; falling back to DESI Legacy Survey.")
    return None, candidates


# -----------------------------------------------------------------------------
# Main Downloader
# -----------------------------------------------------------------------------
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    processed_csv = os.path.join(base_dir, "hudf_processed.csv")
    out_dir = os.path.join(base_dir, "cutouts")
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(processed_csv):
        print(f"Error: {processed_csv} not found. Run pipeline.py first.", file=sys.stderr)
        sys.exit(1)

    catalog = {}
    with open(processed_csv, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            catalog[row["id"]] = row

    print("=" * 72)
    print(" DeepShift: Phase 2.1 - Downloading Hubble / JWST Galaxy Cutouts")
    print("=" * 72)

    first_id = SHOWCASE_GALAXIES[0][0]
    first_row = catalog[first_id]
    primary_hips, all_candidates = probe_best_survey(
        float(first_row["ra"]), float(first_row["dec"])
    )

    print(f"\n[2/3] Downloading {len(SHOWCASE_GALAXIES)} showcase cutouts ({CUTOUT_SIZE_PX}x{CUTOUT_SIZE_PX} px)...")
    manifest = []

    for gal_id, fov_arcsec in SHOWCASE_GALAXIES:
        if gal_id not in catalog:
            print(f"      ! Skipping UVUDF-{gal_id}: not found in hudf_processed.csv")
            continue

        row = catalog[gal_id]
        ra = float(row["ra"])
        dec = float(row["dec"])
        z = float(row["z"])
        epoch = row["epoch"]

        img = None
        used_source = primary_hips or "DESI-LS-DR10"

        # Try primary discovered Hubble/JWST survey first
        if primary_hips:
            try:
                img, _ = fetch_hips_cutout(primary_hips, ra, dec, fov_arcsec)
                used_source = primary_hips
            except Exception:
                img = None

        # Try secondary discovered space-telescope surveys if galaxy sits near tile border
        if img is None:
            for alt_hips in all_candidates[:8]:
                if alt_hips == primary_hips:
                    continue
                try:
                    img, _ = fetch_hips_cutout(alt_hips, ra, dec, fov_arcsec)
                    if img is not None:
                        used_source = alt_hips
                        break
                except Exception:
                    continue

        # Final fallback: DESI Legacy Survey
        if img is None:
            try:
                img, _ = fetch_legacy_survey_cutout(ra, dec, fov_arcsec)
                used_source = "DESI-LS-DR10 (Fallback)"
            except Exception as exc:
                print(f"      ✗ UVUDF-{gal_id} (z={z:.3f}): download failed ({exc})")
                continue

        if img is None:
            print(f"      ✗ UVUDF-{gal_id} (z={z:.3f}): all sources returned blank image")
            continue

        filename = f"UVUDF_{gal_id}.png"
        out_path = os.path.join(out_dir, filename)
        img.save(out_path, format="PNG")

        pixscale_arcsec = fov_arcsec / CUTOUT_SIZE_PX
        manifest.append({
            "id": gal_id,
            "ra": ra,
            "dec": dec,
            "z": z,
            "lookback_gyr": float(row["lookback_gyr"]),
            "dist_mpc": float(row["dist_mpc"]),
            "epoch": epoch,
            "mag_f775w": float(row["mag_f775w"]),
            "nasa_fwhm_px": float(row["fwhm_px"]),
            "nasa_ellipticity": float(row["ellipticity"]),
            "nasa_theta_deg": float(row["theta_deg"]),
            "nasa_d_phys_kpc": float(row["d_phys_kpc"]),
            "fov_arcsec": fov_arcsec,
            "cutout_size_px": CUTOUT_SIZE_PX,
            "cutout_pixscale_arcsec": round(pixscale_arcsec, 5),
            "source_survey": used_source,
            "image_file": filename,
        })
        print(
            f"      ✓ UVUDF-{gal_id:<5} | z={z:<5.3f} | {epoch:<22} | "
            f"FOV={fov_arcsec:.1f}\" ({pixscale_arcsec:.3f}\"/px) | {used_source}"
        )

    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, mode="w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[3/3] Saved {len(manifest)}/{len(SHOWCASE_GALAXIES)} cutouts and manifest to:")
    print(f"      {manifest_path}")
    print("=" * 72)
    print(" Phase 2.1 Complete! Ready for Phase 2.2 (cv_morphology.py).")
    print("=" * 72)


if __name__ == "__main__":
    main()
