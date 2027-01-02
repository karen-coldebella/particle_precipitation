"""
Quantas medidas do PROBA-V/EPT cada corte de e-Chi2 retira, e em que região.
Lê o NetCDF mensal do probav_monthly.py.    Uso: python scripts/probav_chi2_check.py 2015-03
"""
import os
import sys

import numpy as np
import xarray as xr

base = os.environ.get("PROBAV_OUT", "results/probav_monthly")
with xr.open_dataset(f"{base}/netcdf/probav_ept_{sys.argv[1].replace('-', '')}.nc") as ds:
    chi2, lon, lat, L = (ds[v].values for v in ("e_Chi2", "Long", "Lat", "LI"))
    valid = (ds["e_flux"].values > 0).any(axis=1)      # fluxo > 0 em algum canal
lon = (lon + 180) % 360 - 180
sama = (lon > -90) & (lon < 40) & (lat > -50) & (lat < 0)
regions = {"todas": np.ones_like(sama), "SAMA (lon -90 a 40, lat -50 a 0)": sama,
           "SAMA, 1.3 < L < 1.8": sama & (L > 1.3) & (L < 1.8), "fora da SAMA": ~sama}
print(f"{'região':34s}{'medidas':>10s}{'Chi2 < 2':>10s}{'2 a 10':>9s}{'>= 10':>9s}")
for name, r in regions.items():
    c = chi2[r & valid]
    n = max(c.size, 1)
    parts = [(c < 2).sum(), ((c >= 2) & (c < 10)).sum(), (c >= 10).sum()]
    print(f"{name:34s}{c.size:10d}" + "".join(f"{100 * p / n:{w}.2f}%" for p, w in zip(parts, (9, 8, 8))))
