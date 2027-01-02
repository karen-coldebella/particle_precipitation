"""
Compara o fluxo de L x tempo calculado com e-Chi2 < 10 e com e-Chi2 < 2 (CSVs do proba_Lstar_L.py).
Uso: python scripts/probav_compare_chi2.py 2015-03
min_10, min_2 : minutos com fluxo em cada versão
med_10, med_2 : mediana do fluxo desses minutos;  razão = med_2 / med_10
p95_razão     : o mesmo para o percentil 95 (os fluxos mais altos)
"""
import os
import sys

import pandas as pd

month = pd.Period(sys.argv[1], "M")
name = f"probav_ept_lm_{month.start_time:%Y%m%d}_{(month + 1).start_time:%Y%m%d}.csv"
base = os.environ.get("LTIME_OUT", "results/proba_Lstar_L")
a, b = (pd.read_csv(f"{d}/{name}", index_col=0) for d in (base, base + "_chi2_2"))
bins = [(1.0, 1.3), (1.3, 1.8), (1.8, 2.5), (2.5, 3.5), (3.5, 5.0)]
for col in [c for c in a.columns if c.startswith("flux_")]:
    print(f"\n{col[5:].replace('_', '-', 1)}\n{'L':>9s}{'min_10':>8s}{'min_2':>8s}{'med_10':>11s}{'med_2':>11s}{'razão':>8s}{'p95_razão':>11s}")
    for lo, hi in bins:
        x, y = (d.loc[(d["L_m"] >= lo) & (d["L_m"] < hi), col].dropna() for d in (a, b))
        line = f"{lo:4.1f}-{hi:3.1f} {len(x):8d}{len(y):8d}"
        if len(x) and len(y):
            line += (f"{x.median():11.3g}{y.median():11.3g}{y.median() / x.median():8.2f}"
                     f"{y.quantile(.95) / x.quantile(.95):11.2f}")
        print(line)
