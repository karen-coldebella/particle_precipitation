"""
Medidas originais (a cada 2 s) do PROBA-V/EPT em volta de um horário, lidas do NetCDF mensal.
Uso: python scripts/probav_raw_samples.py 2015-03-04T12:46:30
Colunas: fluxo nos 6 canais de elétrons (500-600 ... 2400-8000 keV) e no 1o de prótons, Chi2, FLAG, posição e L do arquivo.
"""
import os
import sys

import pandas as pd
import xarray as xr

t = pd.Timestamp(sys.argv[1])
base = os.environ.get("PROBAV_OUT", "results/probav_monthly")
with xr.open_dataset(f"{base}/netcdf/probav_ept_{t:%Y%m}.nc") as ds:
    d = ds.sel(time=slice(t - pd.Timedelta("45s"), t + pd.Timedelta("45s")))
    out = pd.DataFrame({f"e{k}": d["e_flux"].values[:, k] for k in range(6)}, index=d.time.dt.strftime("%H:%M:%S").values)
    out["p0"] = d["p_flux"].values[:, 0]
    for v in ("e_Chi2", "p_Chi2", "FLAG", "Lat", "Long", "LI"):
        out[v] = d[v].values
print(out.to_string(float_format=lambda x: f"{x:.3g}"))
