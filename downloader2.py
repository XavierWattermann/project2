from astropy.table import Table
import pandas as pd

# Direct NASA/STScI MAST static FITS catalog for Rafelski et al. (2015) UVUDF v2.0
mast_url = "https://archive.stsci.edu/missions/hlsp/uvudf/v2.0/hlsp_uvudf_hst_v2.0_cat.fits"

print("Downloading UVUDF catalog directly from NASA/STScI MAST...")
tbl = Table.read(mast_url, format="fits")

# Filter out multi-dimensional columns (if any) before converting to pandas
single_dim_cols = [name for name in tbl.colnames if len(tbl[name].shape) <= 1]
df = tbl[single_dim_cols].to_pandas()

print("Available columns:", df.columns.tolist())
print(df.head(3))

df.to_csv("hudf_catalog.csv", index=False)
print(f"Saved {len(df)} galaxies to hudf_catalog.csv")
