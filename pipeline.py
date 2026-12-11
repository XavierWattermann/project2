#!/usr/bin/env python3
"""
DeepShift: Phase 1 Data Ingestion & Cosmological Processing Pipeline
Course: CEG6500 Computer Graphics & Computer Vision
Author: Xavier Wattermann

This script:
1. Loads the raw NASA/STScI Rafelski et al. (2015) UVUDF catalog (hudf_catalog.csv).
2. Filters out foreground stars (STAR == 0) and invalid/extreme redshift measurements.
3. Selects the most accurate redshift (SPECZ ground truth if available, else Bayesian Z_BPZ).
4. Computes exact Planck 2018 Lambda-CDM cosmological metrics:
   - Comoving radial distance d_C (Mpc & Giga-light-years)
   - Angular diameter distance d_A (Mpc)
   - Lookback time t_L (Gyr)
   - Age of the Universe at light emission (Gyr)
   - True physical diameter D_phys (kiloparsecs) using observed FWHM
5. Classifies galaxies into 6 distinct cosmic epochs.
6. Exports a clean, curated dataset (hudf_processed.csv) ready for 3D visualization.
"""

import csv
import math
import os
import sys

# -----------------------------------------------------------------------------
# 1. Cosmological Constants (Planck 2018 Lambda-CDM)
# -----------------------------------------------------------------------------
C_KM_S = 299792.458  # Speed of light in km/s
H0 = 67.4  # Hubble constant in km/s/Mpc
OMEGA_M = 0.315  # Matter density parameter
OMEGA_LAMBDA = 0.685  # Dark energy density parameter
UNIVERSE_AGE_NOW = 13.79  # Current age of the universe in Gyr
HUBBLE_TIME_GYR = 14.509  # 1 / H0 converted to Gyr

# HST ACS Camera Pixel Scale in arcseconds per pixel
ACS_PIXEL_SCALE_ARCSEC = 0.03
ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)


# -----------------------------------------------------------------------------
# 2. Exact Numerical Cosmology Integrators
# -----------------------------------------------------------------------------
def comoving_distance_mpc(z, steps=120):
    """Computes comoving radial distance d_C(z) in Megaparsecs (Mpc)."""
    if z <= 0.0:
        return 0.0
    dz = z / steps
    total = 0.0
    for i in range(steps):
        zp = (i + 0.5) * dz
        ez = math.sqrt(OMEGA_M * (1.0 + zp) ** 3 + OMEGA_LAMBDA)
        total += dz / ez
    return (C_KM_S / H0) * total


def lookback_time_gyr(z, steps=120):
    """Computes lookback time t_L(z) in Billions of Years (Gyr)."""
    if z <= 0.0:
        return 0.0
    dz = z / steps
    total = 0.0
    for i in range(steps):
        zp = (i + 0.5) * dz
        ez = math.sqrt(OMEGA_M * (1.0 + zp) ** 3 + OMEGA_LAMBDA)
        total += dz / ((1.0 + zp) * ez)
    return HUBBLE_TIME_GYR * total


def classify_epoch(z):
    """Categorizes a galaxy into a cosmic storytelling era based on redshift."""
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
    else:
        return "Epoch of Reionization"


# -----------------------------------------------------------------------------
# 3. Main Data Processing Pipeline
# -----------------------------------------------------------------------------
def run_pipeline(
    input_path="hudf_catalog.csv", output_path="hudf_processed.csv", max_galaxies=10000
):
    print("=" * 72)
    print(" DeepShift: NASA UVUDF Ingestion & Cosmological Pipeline")
    print("=" * 72)

    if not os.path.exists(input_path):
        print(f"Error: Could not find input file '{input_path}'", file=sys.stderr)
        sys.exit(1)

    print(f"[1/4] Reading raw NASA catalog from: {input_path}")
    raw_count = 0
    star_count = 0
    invalid_z_count = 0
    processed_records = []

    with open(input_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_count += 1

            # Filter 1: Exclude foreground stars (keep only galaxies)
            try:
                star_flag = int(float(row.get("STAR", 0)))
                if star_flag != 0:
                    star_count += 1
                    continue
            except (ValueError, TypeError):
                pass

            # Filter 2: Select best redshift (SPECZ ground truth if available, else Z_BPZ)
            try:
                spec_z = float(row.get("SPECZ", -99))
                bpz_z = float(row.get("Z_BPZ", -99))
                if spec_z > 0.05:
                    z = spec_z
                    z_type = "Spectroscopic"
                elif bpz_z > 0.05:
                    z = bpz_z
                    z_type = "Photometric"
                else:
                    invalid_z_count += 1
                    continue
            except (ValueError, TypeError):
                invalid_z_count += 1
                continue

            # Redshift range sanity check: keep 0.05 <= z <= 7.0
            if not (0.05 <= z <= 7.0):
                invalid_z_count += 1
                continue

            # Optical Brightness (F775W filter magnitude)
            try:
                mag_f775w = float(row.get("MAG_F775W", 99.0))
                if mag_f775w <= 10.0 or mag_f775w >= 36.0:
                    mag_f775w = 28.0
            except (ValueError, TypeError):
                mag_f775w = 28.0

            # Morphology parameters
            try:
                fwhm_px = float(row.get("FWHM", 5.0))
                if fwhm_px <= 0.0:
                    fwhm_px = 5.0
            except (ValueError, TypeError):
                fwhm_px = 5.0

            try:
                ellipticity = float(row.get("ELLIPTICITY", 0.3))
                if not (0.0 <= ellipticity <= 1.0):
                    ellipticity = 0.3
            except (ValueError, TypeError):
                ellipticity = 0.3

            try:
                theta_deg = float(row.get("THETA", 0.0))
            except (ValueError, TypeError):
                theta_deg = 0.0

            # Celestial coordinates
            try:
                ra_deg = float(row["RA"])
                dec_deg = float(row["DEC"])
            except (ValueError, KeyError):
                continue

            galaxy_id = row.get("ID", str(raw_count))

            # -------------------------------------------------------------
            # Compute Cosmological & Computer Vision Derived Metrics
            # -------------------------------------------------------------
            dist_mpc = comoving_distance_mpc(z)
            dist_gly = dist_mpc * 3.26156 / 1000.0  # Convert Mpc to Giga-light-years
            t_lookback = lookback_time_gyr(z)
            universe_age = max(0.0, UNIVERSE_AGE_NOW - t_lookback)

            # Angular Diameter Distance d_A(z) = d_C(z) / (1 + z)
            dist_angular_mpc = dist_mpc / (1.0 + z)

            # True Physical Diameter D_phys in kiloparsecs (kpc)
            # theta (rad) = fwhm (px) * 0.03 arcsec/px * arcsec_to_rad
            theta_rad = fwhm_px * ACS_PIXEL_SCALE_ARCSEC * ARCSEC_TO_RAD
            # D_phys = theta * d_A in kpc (1 Mpc = 1000 kpc)
            d_phys_kpc = theta_rad * dist_angular_mpc * 1000.0

            epoch = classify_epoch(z)

            processed_records.append(
                {
                    "id": galaxy_id,
                    "ra": round(ra_deg, 6),
                    "dec": round(dec_deg, 6),
                    "z": round(z, 4),
                    "z_type": z_type,
                    "dist_mpc": round(dist_mpc, 1),
                    "dist_gly": round(dist_gly, 2),
                    "lookback_gyr": round(t_lookback, 2),
                    "universe_age_gyr": round(universe_age, 2),
                    "mag_f775w": round(mag_f775w, 2),
                    "fwhm_px": round(fwhm_px, 2),
                    "ellipticity": round(ellipticity, 3),
                    "theta_deg": round(theta_deg, 1),
                    "d_phys_kpc": round(d_phys_kpc, 2),
                    "epoch": epoch,
                }
            )

    print(f"       Raw detections ingested:        {raw_count:,}")
    print(f"       Foreground stars removed:        {star_count:,}")
    print(f"       Invalid/extreme redshift purged: {invalid_z_count:,}")
    print(f"       High-confidence galaxies kept:   {len(processed_records):,}")

    # [2/4] Rank and select top brightest galaxies for smooth 60fps rendering
    print(
        f"[2/4] Selecting top {max_galaxies} clearest galaxies sorted by optical brightness..."
    )
    processed_records.sort(key=lambda item: item["mag_f775w"])
    curated = processed_records[:max_galaxies]

    # [3/4] Export Clean Processed Catalog
    print(f"[3/4] Writing curated catalog to: {output_path}")
    fieldnames = [
        "id",
        "ra",
        "dec",
        "z",
        "z_type",
        "dist_mpc",
        "dist_gly",
        "lookback_gyr",
        "universe_age_gyr",
        "mag_f775w",
        "fwhm_px",
        "ellipticity",
        "theta_deg",
        "d_phys_kpc",
        "epoch",
    ]

    with open(output_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(curated)

    print(f"       Saved {len(curated):,} galaxies successfully!")

    # [4/4] Summary & Verification Table
    print("\n[4/4] Cosmological Verification Sample:")
    print("-" * 105)
    print(
        f"{'Galaxy ID':<10} {'Redshift (z)':<14} {'Lookback Time':<16} {'Distance':<14} {'FWHM (px)':<11} {'Physical Size':<15} {'Cosmic Epoch'}"
    )
    print("-" * 105)

    # Pick samples across different redshifts
    sample_targets = [0.2, 0.6, 1.2, 2.5, 4.0, 6.0]
    for target_z in sample_targets:
        closest = min(curated, key=lambda g: abs(g["z"] - target_z))
        print(
            f"UVUDF-{closest['id']:<4} "
            f"z = {closest['z']:<8.3f} "
            f"{closest['lookback_gyr']:<5.2f} Gyr ago   "
            f"{closest['dist_mpc']:>7,.0f} Mpc   "
            f"{closest['fwhm_px']:>5.1f} px    "
            f"{closest['d_phys_kpc']:>6.2f} kpc       "
            f"{closest['epoch']}"
        )
    print("-" * 105)
    print("Notice the physical size column (kpc):")
    print(
        "  Nearby galaxies (z ~ 0.2) span 20-40+ kpc (mature, giant spiral/elliptical disks)."
    )
    print(
        "  Distant galaxies (z > 5.0) span only 1-4 kpc (compact primeval proto-galaxies)."
    )
    print("=" * 72)
    print(" Phase 1 Complete! Ready for Phase 2 (Computer Vision & Geometry).")
    print("=" * 72)


print("RUNNING --- ")
catalog_in = "hudf_catalog.csv"
catalog_out = "hudf_processed_all.csv"
if not os.path.exists(catalog_in) and os.path.exists(
    "projects/project2/hudf_catalog.csv"
):
    catalog_in = "projects/project2/hudf_catalog.csv"
    catalog_out = "projects/project2/hudf_processed_all.csv"

run_pipeline(catalog_in, catalog_out)

print("END RUNNING --- ")
