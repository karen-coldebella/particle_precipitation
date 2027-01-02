#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
probav_monthly.py
=================
Para cada mês, junta os arquivos diários PROBA-V/EPT L1d em um NetCDF e faz o mapa
global de elétrons 500-600 keV (mesmo estilo do read_data.py). Um mês por processo.

    python probav_monthly.py --prepare                   # uma vez, com internet: linhas de costa
    python probav_monthly.py 2015-03                     # um mês
    python probav_monthly.py 2013-06 2026-12 --jobs 64   # vários, em paralelo

Não baixa dados: use antes o probav_download.py. Dias que faltam são avisados e ficam
registrados no atributo "missing_days". Um mês já pronto só é refeito se surgirem dias
novos ou com --overwrite.

Saída em PROBAV_OUT (ou --out):  netcdf/probav_ept_AAAAMM.nc  e  maps/probav_map_500-600keV_AAAAMM.png
"""
import argparse
import calendar
import gzip
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cartopy.crs as ccrs
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyIGRF14 as pyIGRF
import xarray as xr
from cartopy.feature import NaturalEarthFeature
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from probav_download import find_file

HEADER_LINES, N_COLUMNS = 25, 92
VMIN, VMAX = 1e0, 1e7
ALT_KM = 820          # altitude do equador magnético (IGRF): a da órbita do PROBA-V
FLUX_UNITS = "MeV-1 cm-2 s-1 sr-1"

# colunas guardadas (nome: posição no L1d, contando do zero)
TIME_COLS = range(7)                       # Y M D H MI S mS
FLUXES = {"e_flux": range(9, 15), "p_flux": range(15, 25), "he_flux": range(25, 35)}
SCALARS = {"FLAG": 8, "e_Chi2": 64, "p_Chi2": 65, "He_Chi2": 66, "Pitch": 67, "B": 68,
           "Long": 72, "Lat": 73, "Rad": 74, "LU": 80, "MLTU": 84, "LI": 90, "MLTI": 91}


def read_day(path):
    """Colunas usadas de um arquivo diário, com a mesma leitura do read_data.py (25 linhas de cabeçalho)."""
    used = sorted({*TIME_COLS, *SCALARS.values(), *(c for r in FLUXES.values() for c in r)})
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        header = [next(f) for _ in range(HEADER_LINES)]
        first = f.readline().split()
    if len(first) != N_COLUMNS:
        raise ValueError(f"{path.name}: esperava {N_COLUMNS} colunas, encontrei {len(first)}")
    df = pd.read_csv(path, sep=r"\s+", header=None, skiprows=HEADER_LINES, usecols=used, dtype=float)
    return df, "".join(header)


def month_dataset(year, month, files):
    days, headers = zip(*(read_day(f) for f in files))
    df = pd.concat(days, ignore_index=True)
    t = pd.to_datetime(dict(year=df[0], month=df[1], day=df[2], hour=df[3], minute=df[4], second=df[5]))
    t = (t + pd.to_timedelta(df[6], unit="ms")).to_numpy("datetime64[ms]").astype("datetime64[ns]")
    ds = xr.Dataset(coords={"time": t})
    for name, cols in FLUXES.items():
        ds[name] = (("time", name[:-5] + "_channel"), df[list(cols)].to_numpy("float32"),
                    {"units": FLUX_UNITS})
    for name, col in SCALARS.items():
        ds[name] = ("time", df[col].to_numpy("float32"))
    ds.attrs = {"title": f"PROBA-V/EPT L1d, {year}-{month:02d}",
                "source": "UCLouvain/CSR, ESA Space Weather portal",
                "original_header": headers[0]}
    return ds


def magnetic_equator(year, month):
    """Latitude onde a inclinação do IGRF é mais próxima de zero."""
    lons, lats = np.arange(-180, 181, 1.0), np.arange(-30, 30.01, 0.25)
    when = year + (month - 0.5) / 12
    return lons, [lats[np.argmin([abs(pyIGRF.igrf_value(la, lo, ALT_KM, when)[1]) for la in lats])]
                  for lo in lons]


def plot_map(ds, year, month, n_days, dest):
    flux, lon, lat = (v.values for v in (ds["e_flux"][:, 0], ds["Long"], ds["Lat"]))
    good = flux > 0                        # zero não existe em escala log
    cmap = LinearSegmentedColormap.from_list(
        "YlOrRd_cut", plt.get_cmap("YlOrRd")(np.linspace(0.1, 1, 256)))
    pc = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(14, 9), subplot_kw={"projection": pc})
    ax.set_extent((-180, 180, -90, 90), crs=pc)
    sc = ax.scatter(lon[good], lat[good], c=flux[good], cmap=cmap, norm=LogNorm(VMIN, VMAX),
                    s=4, alpha=0.8, transform=pc)
    ax.coastlines(resolution="110m", linewidth=1.3, zorder=5).set_path_effects(
        [pe.withStroke(linewidth=3, foreground="white")])
    line, = ax.plot(*magnetic_equator(year, month), color="#0050d0", linewidth=3, zorder=6, transform=pc)
    gl = ax.gridlines(crs=pc, draw_labels=True, linewidth=1.2, color="gray", alpha=0.5, linestyle="--",
                      xlocs=range(-180, 181, 60), ylocs=range(-90, 91, 30))
    gl.xformatter, gl.yformatter = LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    gl.xlabel_style = gl.ylabel_style = {"size": 20}
    gl.top_labels = gl.right_labels = False
    n_month = calendar.monthrange(year, month)[1]
    partial = "" if n_days == n_month else f" ({n_days} of {n_month} days)"
    ax.set_title(f"PROBA-V/EPT e$^-$ 500–600 keV, {calendar.month_abbr[month]} {year}{partial}",
                 fontsize=24, pad=14)
    cb = fig.colorbar(sc, orientation="horizontal", pad=0.08, shrink=0.7)
    cb.ax.tick_params(labelsize=18)
    cb.set_label(r"Electron flux [MeV$^{-1}$ cm$^{-2}$ s$^{-1}$ sr$^{-1}$]", fontsize=20)
    ax.legend([line], [f"IGRF magnetic equator ({ALT_KM} km)"], loc="lower left", fontsize=14)
    tmp = dest.with_name("." + dest.name)
    fig.savefig(tmp, dpi=200, bbox_inches="tight", format="png")
    os.replace(tmp, dest)
    plt.close(fig)


def run_month(year, month, out, overwrite=False):
    """Faz o que falta de um mês e devolve uma linha de resumo."""
    t0 = time.time()
    all_days = [date(year, month, d) for d in range(1, calendar.monthrange(year, month)[1] + 1)]
    found = {d: f for d in all_days if (f := find_file(d))}
    if not found:
        return f"{year}-{month:02d}: sem dados"
    missing = " ".join(str(d) for d in all_days if d not in found)
    nc = out / "netcdf" / f"probav_ept_{year}{month:02d}.nc"
    png = out / "maps" / f"probav_map_500-600keV_{year}{month:02d}.png"

    ds = None
    if nc.exists() and not overwrite:
        with xr.open_dataset(nc) as old:
            if old.attrs.get("missing_days") == missing:
                if png.exists():
                    return f"{year}-{month:02d}: já estava pronto"
                ds = old[["e_flux", "Long", "Lat"]].load()
    if ds is None:
        ds = month_dataset(year, month, list(found.values()))
        ds.attrs["missing_days"] = missing
        tmp = nc.with_name("." + nc.name)
        ds.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
        os.replace(tmp, nc)                # só aparece com o nome final quando completo
    plot_map(ds, year, month, len(found), png)
    return (f"{year}-{month:02d}: {ds.sizes['time']} medidas, {nc.stat().st_size / 1e6:.0f} MB, "
            f"{time.time() - t0:.0f} s" + (f", faltam: {missing}" if missing else ""))


def month_range(first, last):
    (y, m), end = (tuple(int(x) for x in s.split("-")) for s in (first, last))
    while (y, m) <= end:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def main():
    ap = argparse.ArgumentParser(description="NetCDF mensal e mapa do PROBA-V/EPT")
    ap.add_argument("first", nargs="?", help="primeiro mês, AAAA-MM")
    ap.add_argument("last", nargs="?", help="último mês (padrão: o mesmo)")
    ap.add_argument("--jobs", type=int, default=1, help="meses ao mesmo tempo")
    ap.add_argument("--out", type=Path, default=os.environ.get("PROBAV_OUT"))
    ap.add_argument("--overwrite", action="store_true", help="refaz meses já prontos")
    ap.add_argument("--prepare", action="store_true", help="baixa as linhas de costa (precisa de internet)")
    a = ap.parse_args()
    if a.prepare:
        n = len(list(NaturalEarthFeature("physical", "coastline", "110m").geometries()))
        print(f"Linhas de costa prontas ({n})")
        return 0
    if not a.first or not a.out:
        ap.error("informe o mês e a pasta de saída (--out ou PROBAV_OUT; na JACI: source jaci/env.sh)")
    for sub in ("netcdf", "maps"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    try:
        months = list(month_range(a.first, a.last or a.first))
    except ValueError:
        ap.error("use AAAA-MM, por exemplo: 2015-03")
    print(f"{len(months)} mês(es), {a.jobs} por vez -> {a.out}", flush=True)
    failed = []
    with ProcessPoolExecutor(min(a.jobs, len(months) or 1)) as pool:
        jobs = {pool.submit(run_month, y, m, a.out, a.overwrite): f"{y}-{m:02d}" for y, m in months}
        for job in as_completed(jobs):
            try:
                print(job.result(), flush=True)
            except Exception as err:       # um mês com problema não derruba os outros
                failed.append(jobs[job])
                print(f"{jobs[job]}: ERRO {type(err).__name__}: {err}", flush=True)
    if failed:
        print("Falharam:", ", ".join(sorted(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
