"""
O que muda se a mediana de cada minuto incluir os zeros e o piso (hoje eles saem antes da mediana).
Usa o NetCDF mensal e o CSV com e-Chi2 < 2; não recalcula o L.    Uso: python scripts/probav_compare_median.py 2015-03
hoje   : minutos com fluxo na figura atual          ficam : % que continua com fluxo na versão nova
med_hoje, med_nova : mediana do fluxo nas duas      razão : med_nova / med_hoje, nos minutos que ficam nas duas
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

FLOORS = (165.0, 113.0, 124.0, 104.0, 1.51, 0.39)
month = pd.Period(sys.argv[1], "M")
name = f"probav_ept_lm_{month.start_time:%Y%m%d}_{(month + 1).start_time:%Y%m%d}.csv"
old = pd.read_csv(os.environ.get("LTIME_OUT", "results/proba_Lstar_L") + "_chi2_2/" + name, index_col=0, parse_dates=True)
cols = [c for c in old.columns if c.startswith("flux_")]
with xr.open_dataset(f"{os.environ.get('PROBAV_OUT', 'results/probav_monthly')}/netcdf/probav_ept_{month.start_time:%Y%m}.nc") as ds:
    raw = pd.DataFrame(ds["e_flux"].values.astype(float), index=ds.time.values, columns=cols)
    raw[~(ds["e_Chi2"].values < 2)] = np.nan
raw = raw.where(raw >= 0)                                   # negativo = medida filtrada pela equipe do EPT
new = raw.groupby(raw.index.floor("60s") + pd.Timedelta("30s")).median()
new = new.where(new > np.array(FLOORS) * (1 + 1e-6)).reindex(old.index)
for c in cols:
    print(f"\n{c[5:].replace('_', '-', 1)}\n{'L':>9s}{'hoje':>7s}{'ficam':>8s}{'med_hoje':>11s}{'med_nova':>11s}{'razão':>8s}")
    for lo, hi in [(1.0, 1.3), (1.3, 1.8), (1.8, 2.5), (2.5, 3.5), (3.5, 5.0)]:
        r = (old["L_m"] >= lo) & (old["L_m"] < hi)
        x, y = old.loc[r, c].dropna(), new.loc[r, c].dropna()
        both = x.index.intersection(y.index)
        line = f"{lo:4.1f}-{hi:3.1f} {len(x):7d}{100 * len(y) / max(len(x), 1):7.0f}%"
        if len(both):
            line += f"{x.median():11.3g}{y.median():11.3g}{(y[both] / x[both]).median():8.2f}"
        print(line)
