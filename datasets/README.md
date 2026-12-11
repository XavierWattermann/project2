# Project 2: Multi-Survey Galaxy Datasets

This directory contains curated astronomical catalogs processed into standardized Planck 2018 $\Lambda\text{CDM}$ 3D coordinates for WebGL exploration.

## Included Surveys (9 Datasets)

1. **`hudf_curated.csv`** (2,000 galaxies, $z = 0.05\text{--}5.83$)
   - NASA/STScI Hubble Ultra Deep Field (Rafelski et al. 2015 UVUDF), prioritizing spectroscopic redshifts and resolved morphologies.
2. **`jwst_jades_goodss.csv`** (3,000 galaxies, $z = 0.07\text{--}14.67$)
   - **JWST JADES DR2 GOODS-South Deep** (NIRCam photometry + 867 spatially matched DR3 NIRSpec spectroscopic redshifts out to Cosmic Dawn).
3. **`jwst_jades_goodsn_spec.csv`** (1,029 galaxies, $z = 0.14\text{--}10.60$)
   - **JWST JADES DR3 GOODS-North NIRSpec** 100% spectroscopic redshift catalog.
4. **`candels_goodsn.csv`** (3,000 galaxies, $z = 0.07\text{--}6.40$)
   - **CANDELS GOODS-North** (Barro et al. 2019 + CANDELS v2 redshifts), 100% spectroscopic sample.
5. **`candels_uds.csv`** (3,000 galaxies, $z = 0.02\text{--}9.85$)
   - **CANDELS UKIDSS Ultra-Deep Survey (UDS)** (692 spectroscopic + high-confidence photometric sources).
6. **`candels_cosmos.csv`** (3,000 galaxies, $z = 0.02\text{--}9.96$)
   - **CANDELS COSMOS** (1,111 spectroscopic + multi-band HST WFC3 sources).
7. **`candels_goodss.csv`** (3,000 galaxies, $z = 0.02\text{--}9.97$)
   - **CANDELS GOODS-South** (2,312 spectroscopic + wide GOODS-S sources surrounding the HUDF).
8. **`candels_egs.csv`** (3,000 galaxies, $z = 0.02\text{--}9.69$)
   - **CANDELS Extended Groth Strip (EGS)** (2,526 spectroscopic + HST WFC3 sources; same field as JWST CEERS).
9. **`hudf_complete.csv`** (9,890 galaxies, $z = 0.05\text{--}6.95$)
   - Complete UVUDF deep-field catalog down to $m_{\text{AB}} \approx 30$.

## Adding Custom Minimal Datasets

`build_navigator.py` automatically computes Planck 2018 cosmology (`dist_mpc`, `dist_gly`, `lookback_gyr`, `universe_age_gyr`, `epoch`, and `d_phys_kpc`) on the fly if omitted. At minimum, any new `.csv` placed in this folder only needs:
- `id`
- `ra`, `dec` (decimal degrees)
- `z` (redshift)

Optional columns (`mag_f775w`, `fwhm_px`, `d_phys_kpc`, `ellipticity`, `theta_deg`, `z_type`) are used automatically when present and safely defaulted when omitted.
