# pip install astroquery
from astroquery.vizier import Vizier
import pandas as pd

# Remove row limit (default is 50 rows)
Vizier.ROW_LIMIT = -1

# Query the Rafelski et al. (2015) UVUDF catalog (J/AJ/150/31)
catalogs = Vizier.get_catalogs("J/AJ/150/31")
df = catalogs[0].to_pandas()

# Inspect available columns (includes RAJ2000, DEJ2000, zspec, zphot, F775Wmag, etc.)
print(df.columns.tolist())

# Save straight to CSV
df.to_csv("hudf_catalog.csv", index=False)
print(f"Saved {len(df)} galaxies to hudf_catalog.csv")
