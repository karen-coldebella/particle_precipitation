#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
proba_v_lstar_time.py
=====================
L*-time spectrogram of PROBA-V/EPT electron flux, two panels:

    panel 1: 500-600 keV      panel 2: 600-700 keV
    x = time (UTC)   y = L*   color = differential electron flux
                              [1/(s cm2 sr MeV)]

Pipeline
--------
    1. read the EPT L1d daily files already saved in Config.PROBAV_DIR,
    2. quality-mask, bin in time (Config.BIN_S) -> pandas DataFrame,
    3. compute L* along the PROBA-V orbit with IRBEM (same machinery, same
       Qin-Denton drivers and same disk cache as global_field_map.py),
    4. grid the DataFrame in (time, L*) cells and plot.

This file IMPORTS global_field_map.py (put both in the same folder): the drivers
(Qin-Denton / OMNI2), the IRBEM import and the disk cache are reused from there.

Data
----
The EPT L1d files are NOT downloaded by this script.  Download them by hand from
the ESA SWE portal (https://swe.ssa.esa.int/space-radiation -> contributions ->
Center for Space Radiations, UCLouvain/CSR) and save them (gz or not) as

    <PROBAV_DIR>/YYYYMM/PROBAV_EPT_YYYYMMDD_L1d.dat.gz

(files placed directly in <PROBAV_DIR>/ are also found).  Note: in the data
files the flux refers to a given "pitch angle", i.e. the viewing direction of
the EPT with respect to the magnetic field.

Usage
-----
    python proba_v_lstar_time.py
    python proba_v_lstar_time.py --start 2015-06-22 --end 2015-06-24
    python proba_v_lstar_time.py --data-dir /other/folder/PROBAV_EPT
    python proba_v_lstar_time.py --lstar-field IGRF          # no external field
    python proba_v_lstar_time.py --lstar-field EXTERNAL --model T05 --bin-s 120

Required packages: numpy, pandas, matplotlib, spacepy (with IRBEM), and
everything global_field_map.py imports at module level (cartopy).

All times are UTC.  Distances in Earth radii (Re = 6371.2 km, as in IRBEM).
"""

#%%
# =============================================================================
# SECTION 0 - IMPORTS
# =============================================================================
import argparse
import gzip
import hashlib
import io
import time
import warnings
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm

import spacepy, spacepy.time   # garante o spacepy.rc completo antes de qualquer worker

# Reused from the map script (same folder).
from global_field_map import (Config as MapConfig, get_omnivals, _irbem, disk_cache,
                              lstar_ext_model, lstar_field_label, RE_KM)



#%%
# =============================================================================
# SECTION 1 - CONFIGURATION  (the only place you normally edit)
# =============================================================================
@dataclass
class Config:
    # ---- period (END is exclusive) ------------------------------------------
    START: datetime = datetime(2015, 6, 21)
    END: datetime = datetime(2015, 6, 26)

    # ---- energy channels: (panel label, column of the L1d file) -------------
    # Channel 1 of EPT = 500-600 keV and channel 2 = 600-700 keV (Pierrard
    # et al.); in the file they are the columns e-fl-00 and e-fl-01.  The header
    # of the file is printed on the first read: CHECK the energy limits there.
    CHANNELS: tuple = (("500-600 keV", "e-fl-00"),
                       ("600-700 keV", "e-fl-01"))

    # ---- local data ---------------------------------------------------------
    # Folder with the manually downloaded files: PROBAV_DIR/YYYYMM/<file>
    PROBAV_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/PROBAV_EPT"
    PRINT_HEADER: bool = True               # print the header of the first file read

    # ---- quality control ----------------------------------------------------
    # Samples with e-Chi2 >= CHI2_MAX are discarded (None = no chi2 cut).  The
    # chi2 percentiles are printed so you can choose a value.
    CHI2_MAX: Optional[float] = None
    # Keep only samples whose local pitch angle (folded to 0-90 deg) is inside
    # (min, max).  None = keep all.  L* below is computed for LOCALLY MIRRORING
    # particles (see LSTAR_ALPHA_DEG), so (60, 90) keeps the consistent samples.
    PA_RANGE: Optional[tuple] = None

    # ---- time binning / DataFrame -------------------------------------------
    BIN_S: int = 60                         # seconds; flux = median, position = mean

    # ---- L* -----------------------------------------------------------------
    LSTAR_FIELD: str = "EXTERNAL"           # "IGRF" or "EXTERNAL" (as in global_field_map)
    EXTERNAL_MODEL: str = "T05"
    # Local pitch angle used in IRBEM.  IRBEM takes ONE list of pitch angles for
    # all points, so a per-sample pitch angle is not possible in one call; 90 deg
    # = particles mirroring at the satellite, the natural choice for a LEO
    # detector (L* is then the drift shell through the spacecraft position).
    LSTAR_ALPHA_DEG: float = 90.0
    CHUNK: int = 240                        # points per IRBEM call (= cache unit)
    QD_DIR: str = "QinDenton"
    CACHE_DIR: str = ".map_cache"

    # ---- plot ---------------------------------------------------------------
    TIME_BIN_H: float = 2.0                 # hours per column
    L_MIN: float = 1.5
    L_MAX: float = 6.0
    L_BIN: float = 0.1
    CMAP: str = "jet"
    VMIN: Optional[float] = None            # None = 1st percentile of each panel
    VMAX: Optional[float] = None            # None = 99.5th percentile of each panel
    OUTPUT_DIR: str = "figures"
    OUTPUT: str = ""                        # empty = automatic name
    SAVE_CSV: bool = True                   # also save the DataFrame
    DPI: int = 200
    SHOW: bool = True


def ch_name(label):
    """'500-600 keV' -> 'flux_500_600keV' (DataFrame column name)."""
    return "flux_" + label.replace(" ", "").replace("-", "_")


#%%
# =============================================================================
# SECTION 2 - FIND AND READ PROBA-V/EPT L1d FILES (local)
# =============================================================================
def get_day_file(cfg, day):
    """Local path of the L1d file of `day` (gz or plain text), or None."""
    base = Path(cfg.PROBAV_DIR).expanduser()
    name = f"PROBAV_EPT_{day:%Y%m%d}_L1d.dat"
    for folder in (base / f"{day:%Y%m}", base):
        for cand in (folder / (name + ".gz"), folder / name):
            if cand.exists() and cand.stat().st_size > 0:
                return cand
    warnings.warn(f"{day:%Y-%m-%d}: file '{name}[.gz]' not found in "
                  f"'{base / f'{day:%Y%m}'}': day skipped.")
    return None


_HEADER_PRINTED = False


def read_ept_file(path, cfg):
    """
    Read one EPT L1d file.  The header line (column names) is found by looking
    for 'e-fl-00', so a different number of comment lines does not matter.
    Returns a DataFrame with: time, chi2, flux columns of cfg.CHANNELS, pitch,
    rad_km, lon, lat.
    """
    global _HEADER_PRINTED
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        lines = fh.read().splitlines()
    names = None
    hdr = None
    for i, ln in enumerate(lines[:200]):
        toks = ln.replace("#", " ").split()
        if "e-fl-00" in toks:
            names, hdr = toks, i
            break
    if names is None:
        raise ValueError(f"'{path}': no header line with 'e-fl-00' in the first 200 lines. "
                         "First lines:\n" + "\n".join(lines[:30]))
    if cfg.PRINT_HEADER and not _HEADER_PRINTED:
        print(f"--- header of {Path(path).name} (lines before the column names) ---")
        print("\n".join(lines[:hdr + 1]))
        print("--- end of header ---")
        _HEADER_PRINTED = True

    rows = [ln for ln in lines[hdr + 1:] if ln.strip() and not ln.lstrip().startswith("#")]
    if not rows:
        raise ValueError(f"'{path}' has no data rows.")
    if len(rows[0].split()) != len(names):
        raise ValueError(f"'{path}': {len(names)} column names but {len(rows[0].split())} "
                         "values in the first data row.")
    d = pd.read_csv(io.StringIO("\n".join(rows)), sep=r"\s+", header=None, names=names)

    need = ["Y", "M", "D", "H", "MI", "S", "mS", "e-Chi2", "Pitch", "Rad", "Long", "Lat"]
    need += [c for _, c in cfg.CHANNELS]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise KeyError(f"'{path}' lacks the columns {missing}.  Available: {list(d.columns)}")

    t = pd.to_datetime(pd.DataFrame({"year": d["Y"], "month": d["M"], "day": d["D"],
                                     "hour": d["H"], "minute": d["MI"], "second": d["S"]}))
    t = t + pd.to_timedelta(d["mS"], unit="ms")
    out = pd.DataFrame({"time": t, "chi2": d["e-Chi2"], "pitch": d["Pitch"],
                        "rad_km": d["Rad"], "lon": d["Long"], "lat": d["Lat"]})
    for _, col in cfg.CHANNELS:
        out[col] = d[col].astype(float)
    return out


def load_proba_v(cfg):
    """Read all days of [START, END) from the local folder."""
    first = datetime(cfg.START.year, cfg.START.month, cfg.START.day)
    last = cfg.END - timedelta(seconds=1)
    last = datetime(last.year, last.month, last.day)
    frames = []
    day = first
    while day <= last:
        path = get_day_file(cfg, day)
        if path is not None:
            try:
                frames.append(read_ept_file(path, cfg))
                print(f"  {day:%Y-%m-%d}: {len(frames[-1])} samples read  ({path.name})")
            except Exception as err:
                warnings.warn(f"{day:%Y-%m-%d}: could not read '{path}' ({type(err).__name__}: {err})")
        day += timedelta(days=1)
    if not frames:
        raise RuntimeError(f"No PROBA-V/EPT data could be read from '{cfg.PROBAV_DIR}' "
                           "(see the warnings above).")
    return pd.concat(frames, ignore_index=True)


#%%
# =============================================================================
# SECTION 3 - CLEAN AND BIN  ->  DataFrame
# =============================================================================
def bin_proba_v(raw, cfg):
    """
    Quality mask + time binning.  Returns a DataFrame indexed by the CENTER of
    each time bin with columns: one flux column per channel (median of the bin),
    pitch_deg, lat, lon, rad_Re (means of the bin), n_samples.
    """
    df = raw[(raw["time"] >= cfg.START) & (raw["time"] < cfg.END)].copy()
    if df.empty:
        raise RuntimeError("No samples inside [START, END).")
    flux_cols = [c for _, c in cfg.CHANNELS]

    # radius: geocentric km (expected ~7190 km at 820 km altitude).  If the
    # numbers look like an altitude, add the Earth radius.
    if np.nanmedian(df["rad_km"]) < 3000.0:
        warnings.warn("'Rad' looks like an altitude (< 3000 km): adding the Earth radius.")
        df["rad_km"] = df["rad_km"] + RE_KM
    print(f"  median geocentric radius = {np.nanmedian(df['rad_km']):.0f} km")

    q = np.nanpercentile(df["chi2"], [50, 90, 99])
    print(f"  e-Chi2 percentiles 50/90/99 = {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}")
    if cfg.CHI2_MAX is not None:
        bad = ~(df["chi2"] < cfg.CHI2_MAX)
        df.loc[bad, flux_cols] = np.nan
        print(f"  chi2 >= {cfg.CHI2_MAX}: {int(bad.sum())} samples masked")
    for c in flux_cols:
        df.loc[~(df[c] > 0), c] = np.nan            # zero / negative / fill -> NaN

    p = df["pitch"].to_numpy(float)
    p = np.where((p >= 0) & (p <= 180), p, np.nan)
    df["pa"] = np.where(p > 90, 180 - p, p)         # fold to 0-90 deg
    if cfg.PA_RANGE is not None:
        lo, hi = cfg.PA_RANGE
        df = df[(df["pa"] >= lo) & (df["pa"] <= hi)]
        print(f"  pitch-angle cut {lo}-{hi} deg: {len(df)} samples kept")

    df["tbin"] = df["time"].dt.floor(f"{int(cfg.BIN_S)}s")
    lonr = np.deg2rad(df["lon"])
    df["lx"], df["ly"] = np.cos(lonr), np.sin(lonr)  # circular mean of longitude
    g = df.groupby("tbin")
    out = pd.DataFrame({ch_name(lab): g[col].median() for lab, col in cfg.CHANNELS})
    out["pitch_deg"] = g["pa"].mean()
    out["lat"] = g["lat"].mean()
    out["lon"] = np.rad2deg(np.arctan2(g["ly"].mean(), g["lx"].mean()))
    out["rad_Re"] = g["rad_km"].mean() / RE_KM
    out["n_samples"] = g.size()
    out.index = out.index + pd.Timedelta(seconds=cfg.BIN_S / 2.0)
    out.index.name = "time"
    fcols = [ch_name(lab) for lab, _ in cfg.CHANNELS]
    out = out.dropna(subset=fcols, how="all")
    out = out.dropna(subset=["lat", "lon", "rad_Re"])
    print(f"  DataFrame: {len(out)} time bins of {cfg.BIN_S} s")
    return out


#%%
# =============================================================================
# SECTION 4 - L* ALONG THE PROBA-V ORBIT
# =============================================================================
def add_lstar(df, cfg, mcfg):
    """
    Add the column 'L_star' to `df`.  IRBEM get_Lstar is called in chunks of
    cfg.CHUNK points, each chunk cached on disk (an interrupted run resumes).
    Same field as Layer B of global_field_map.py:
        LSTAR_FIELD = 'IGRF'     -> extMag '0'
        LSTAR_FIELD = 'EXTERNAL' -> IGRF + EXTERNAL_MODEL (Qin-Denton drivers)
    NaN where IRBEM gives no L* (open / non-closed drift shell, loss cone...).
    """
    ext = lstar_ext_model(mcfg)
    irb, spc, spt = _irbem()
    n = len(df)
    t = df.index.to_pydatetime()
    xyz = np.column_stack([df["rad_Re"].to_numpy(float),
                           df["lat"].to_numpy(float),
                           df["lon"].to_numpy(float)])          # GEO spherical: r, lat, lon
    L = np.full(n, np.nan)
    n_chunks = int(np.ceil(n / cfg.CHUNK))
    t_start = time.time()
    print(f"Computing L* ({lstar_field_label(mcfg)}, alpha = {cfg.LSTAR_ALPHA_DEG:g} deg) "
          f"for {n} points in {n_chunks} chunks of {cfg.CHUNK}...")

    for k, i0 in enumerate(range(0, n, cfg.CHUNK)):
        sl = slice(i0, min(n, i0 + cfg.CHUNK))
        key = dict(kind="probav_lstar", t0=t[sl][0].isoformat(), n=int(sl.stop - sl.start),
                   ext=str(ext), alpha=float(cfg.LSTAR_ALPHA_DEG),
                   h=hashlib.sha1(np.round(xyz[sl], 4).tobytes()).hexdigest())

        def _calc(sl=sl):
            ticks = spt.Ticktock(list(t[sl]), "UTC")
            loci = spc.Coords(xyz[sl], "GEO", "sph", units=["Re", "deg", "deg"], ticks=ticks)
            omnivals = get_omnivals(mcfg, ticks, ext)
            out = irb.get_Lstar(ticks, loci, alpha=[cfg.LSTAR_ALPHA_DEG],
                                extMag=ext, omnivals=omnivals)
            v = np.asarray(out["Lstar"], dtype=float)[:, 0]
            v[(v <= 0) | (v > 50) | ~np.isfinite(v)] = np.nan   # IRBEM fill = -1e31
            return v

        try:
            L[sl] = disk_cache(mcfg, key, _calc)
        except Exception as err:
            warnings.warn(f"L* chunk {k + 1}/{n_chunks} failed ({type(err).__name__}: {err}); "
                          "NaN for these points.")
        el = time.time() - t_start
        print(f"  chunk {k + 1}/{n_chunks} done, {el:.0f} s elapsed", flush=True)

    out = df.copy()
    out["L_star"] = L
    print(f"  L* valid for {int(np.isfinite(L).sum())} of {n} points")
    return out


#%%
# =============================================================================
# SECTION 5 - PLOT
# =============================================================================
def grid_lstar_time(df, col, cfg):
    """Median of `col` in (L*, time) cells.  Returns edges_t [datetime], edges_L, Z[nL, nT]."""
    step_s = cfg.TIME_BIN_H * 3600.0
    n_t = int(np.ceil((cfg.END - cfg.START).total_seconds() / step_s))
    edges_t = [cfg.START + timedelta(seconds=k * step_s) for k in range(n_t + 1)]
    edges_L = np.arange(cfg.L_MIN, cfg.L_MAX + 1e-9, cfg.L_BIN)
    n_L = len(edges_L) - 1

    secs = np.asarray((df.index - cfg.START).total_seconds(), dtype=float)
    ti = np.floor(secs / step_s).astype(int)
    li = np.floor((df["L_star"].to_numpy(float) - cfg.L_MIN) / cfg.L_BIN)
    f = df[col].to_numpy(float)
    ok = np.isfinite(li) & np.isfinite(f) & (ti >= 0) & (ti < n_t)
    li = np.where(ok, li, -1).astype(int)
    ok &= (li >= 0) & (li < n_L)

    Z = np.full((n_L, n_t), np.nan)
    if ok.any():
        med = pd.DataFrame({"li": li[ok], "ti": ti[ok], "f": f[ok]}).groupby(["li", "ti"])["f"].median()
        Z[med.index.get_level_values(0), med.index.get_level_values(1)] = med.to_numpy()
    return edges_t, edges_L, Z


def plot_lstar_time(df, cfg, field_label, title):
    """Two (or more) stacked panels: x = time, y = L*, color = flux (log scale)."""
    n = len(cfg.CHANNELS)
    fig, axes = plt.subplots(n, 1, figsize=(13, 3.6 * n), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap(cfg.CMAP).copy()
    cmap.set_bad("0.88")

    for ax, (label, _col) in zip(axes, cfg.CHANNELS):
        edges_t, edges_L, Z = grid_lstar_time(df, ch_name(label), cfg)
        fin = Z[np.isfinite(Z)]
        if fin.size == 0:
            warnings.warn(f"{label}: no valid (flux, L*) cell to plot.")
            ax.set_title(f"{label}  (no data)", loc="left")
            continue
        vmin = cfg.VMIN if cfg.VMIN is not None else np.nanpercentile(fin, 1)
        vmax = cfg.VMAX if cfg.VMAX is not None else np.nanpercentile(fin, 99.5)
        if not vmax > vmin:
            vmin, vmax = fin.min() / 2, fin.max() * 2
        x = mdates.date2num(edges_t)
        pc = ax.pcolormesh(x, edges_L, np.ma.masked_invalid(Z), cmap=cmap,
                           norm=LogNorm(vmin=vmin, vmax=vmax), shading="flat")
        cb = fig.colorbar(pc, ax=ax, pad=0.01)
        cb.set_label("Electron flux  [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$]")
        ax.set_ylim(cfg.L_MIN, cfg.L_MAX)
        ax.set_ylabel("L*")
        ax.set_title(f"PROBA-V/EPT  {label}", loc="left", fontsize=11)
        ax.grid(alpha=0.25, lw=0.4)

    axes[-1].xaxis_date()
    loc = mdates.AutoDateLocator()
    axes[-1].xaxis.set_major_locator(loc)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    axes[-1].set_xlim(mdates.date2num(cfg.START), mdates.date2num(cfg.END))
    axes[-1].set_xlabel("UTC")
    fig.suptitle(f"{title}   |   L*: {field_label}   |   bins: {cfg.TIME_BIN_H:g} h x "
                 f"{cfg.L_BIN:g} L*", fontsize=12)
    return fig


#%%
# =============================================================================
# SECTION 6 - MAIN
# =============================================================================
def parse_args(cfg):
    p = argparse.ArgumentParser(description="PROBA-V/EPT electron flux in L*-time")
    p.add_argument("--start", help="UTC, e.g. 2015-06-22 or 2015-06-22T06:00")
    p.add_argument("--end", help="UTC (exclusive)")
    p.add_argument("--data-dir", help="folder with the EPT L1d files (PROBAV_DIR)")
    p.add_argument("--lstar-field", help="IGRF or EXTERNAL")
    p.add_argument("--model", help="external field model (T89, T96, T01, T01STORM, T05)")
    p.add_argument("--bin-s", type=int, help="time bin of the DataFrame, seconds")
    p.add_argument("--output", help="output file name")
    p.add_argument("--no-show", action="store_true", help="do not open the figure window")
    a, _unknown = p.parse_known_args()      # ignores extra args (Jupyter/Spyder)
    if a.start:
        cfg = replace(cfg, START=datetime.fromisoformat(a.start))
    if a.end:
        cfg = replace(cfg, END=datetime.fromisoformat(a.end))
    if a.data_dir:
        cfg = replace(cfg, PROBAV_DIR=a.data_dir)
    if a.lstar_field:
        cfg = replace(cfg, LSTAR_FIELD=a.lstar_field.strip().upper())
    if a.model:
        cfg = replace(cfg, EXTERNAL_MODEL=a.model.strip().upper())
    if a.bin_s:
        cfg = replace(cfg, BIN_S=a.bin_s)
    if a.output:
        cfg = replace(cfg, OUTPUT=a.output)
    if a.no_show:
        cfg = replace(cfg, SHOW=False)
    return cfg


def main():
    cfg = parse_args(Config())
    mcfg = MapConfig(EXTERNAL_MODEL=cfg.EXTERNAL_MODEL, LSTAR_FIELD=cfg.LSTAR_FIELD,
                     QD_DIR=cfg.QD_DIR, CACHE_DIR=cfg.CACHE_DIR)
    lstar_ext_model(mcfg)                   # validates LSTAR_FIELD before any work

    print(f"PROBA-V/EPT | {cfg.START:%Y-%m-%d %H:%M} -> {cfg.END:%Y-%m-%d %H:%M} UTC")
    raw = load_proba_v(cfg)
    df = bin_proba_v(raw, cfg)
    df = add_lstar(df, cfg, mcfg)

    out_dir = Path(cfg.OUTPUT_DIR).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"probav_ept_lstar_{cfg.START:%Y%m%d}_{cfg.END:%Y%m%d}"
    if cfg.SAVE_CSV:
        csv_path = out_dir / f"{stem}.csv"
        df.to_csv(csv_path)
        print(f"DataFrame saved: {csv_path.resolve()}")
    print(df.head())

    fig = plot_lstar_time(df, cfg, lstar_field_label(mcfg),
                          f"{cfg.START:%Y-%m-%d} to {cfg.END:%Y-%m-%d}")
    fig_path = out_dir / (cfg.OUTPUT or f"{stem}.png")
    fig.savefig(fig_path, dpi=cfg.DPI, bbox_inches="tight")
    print(f"Figure saved successfully: {fig_path.resolve()}")
    if cfg.SHOW:
        plt.show()
    return df


if __name__ == "__main__":
    main()

# %%


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
proba_v_lstar_time.py   (v2)
============================
L-time spectrogram of PROBA-V/EPT electron flux, two panels:

    panel 1: 500-600 keV      panel 2: 600-700 keV
    x = time (UTC)   y = L (or L*)   color = differential electron flux
                                     [1/(s cm2 sr MeV)]

What changed with respect to v1 (and why)
-----------------------------------------
    * L* is only defined for a CLOSED drift shell.  For a LEO detector at
      ~820 km and local pitch angle ~90 deg, the particles seen outside the
      South Atlantic Anomaly are in the drift loss cone (they hit the
      atmosphere before closing a drift shell), so IRBEM returns no L* for
      most of the orbit (v1: only 397 of 1382 points).  The McIlwain L (Lm)
      is returned by the SAME IRBEM call and does not need a closed shell, so
      the default y axis is now Lm (Config.L_AXIS = "LM").  "LSTAR" gives the
      old behaviour and "LI" uses the L-shell column already in the EPT file.
    * Quality control: e-Chi2 cut on by default, FLAG is read and reported,
      and the quantized "floor" flux (same value repeated for many samples,
      e.g. 165.0 / 113.0 in the first bins) is detected and masked.
    * Default plot = scatter of the actual 60-s samples (PLOT_MODE="SCATTER");
      the binned grid ("GRID") is still available and is coarser by default
      in L (0.2) and finer in time (1 h).
    * A diagnostic figure (lon x lat map of valid / NaN L* and Lm) is saved
      next to the main figure.

Pipeline
--------
    1. read the EPT L1d daily files already saved in Config.PROBAV_DIR,
    2. quality-mask, bin in time (Config.BIN_S) -> pandas DataFrame,
    3. compute Lm and L* along the PROBA-V orbit with IRBEM (same machinery,
       same Qin-Denton drivers and same disk cache as global_field_map.py),
    4. plot (scatter or gridded) against the chosen L axis.

This file IMPORTS global_field_map.py (put both in the same folder): the drivers
(Qin-Denton / OMNI2), the IRBEM import and the disk cache are reused from there.

Data
----
The EPT L1d files are NOT downloaded by this script.  Download them by hand from
the ESA SWE portal (https://swe.ssa.esa.int/space-radiation -> contributions ->
Center for Space Radiations, UCLouvain/CSR) and save them (gz or not) as

    <PROBAV_DIR>/YYYYMM/PROBAV_EPT_YYYYMMDD_L1d.dat.gz

(files placed directly in <PROBAV_DIR>/ are also found).  Note: in the data
files the flux refers to a given "pitch angle", i.e. the viewing direction of
the EPT with respect to the magnetic field.

Caveats (physics)
-----------------
    * At LEO, local pitch angle ~90 deg means a very small EQUATORIAL pitch
      angle (edge of the loss cone).  The flux there depends strongly on
      longitude (SAA) and hemisphere even at fixed L: do not read the plot as
      an equatorial flux.
    * EPT electron channels below L ~ 2 (inner belt / SAA) are very likely
      contaminated by energetic protons (the e-Chi2 99th percentile is huge).
      A dashed line marks L_CONTAM_LINE; treat the flux below it with care.

Usage
-----
    python proba_v_lstar_time.py
    python proba_v_lstar_time.py --start 2015-06-22 --end 2015-06-24
    python proba_v_lstar_time.py --data-dir /other/folder/PROBAV_EPT
    python proba_v_lstar_time.py --l-axis LSTAR              # strict L* (sparse)
    python proba_v_lstar_time.py --l-axis LI                 # L from the EPT file
    python proba_v_lstar_time.py --plot-mode GRID --chi2-max 5
    python proba_v_lstar_time.py --lstar-field IGRF          # no external field
    python proba_v_lstar_time.py --lstar-field EXTERNAL --model T05 --bin-s 120

Required packages: numpy, pandas, matplotlib, spacepy (with IRBEM), and
everything global_field_map.py imports at module level (cartopy).

All times are UTC.  Distances in Earth radii (Re = 6371.2 km, as in IRBEM).
"""

#%%
# =============================================================================
# SECTION 0 - IMPORTS
# =============================================================================
import argparse
import gzip
import hashlib
import io
import time
import warnings
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm

import spacepy, spacepy.time   # garante o spacepy.rc completo antes de qualquer worker

# Reused from the map script (same folder).
from global_field_map import (Config as MapConfig, get_omnivals, _irbem, disk_cache,
                              lstar_ext_model, lstar_field_label, RE_KM)


#%%
# =============================================================================
# SECTION 1 - CONFIGURATION  (the only place you normally edit)
# =============================================================================
@dataclass
class Config:
    # ---- period (END is exclusive) ------------------------------------------
    START: datetime = datetime(2015, 6, 20)
    END: datetime = datetime(2015, 6, 26)

    # ---- energy channels: (panel label, column of the L1d file) -------------
    # Header of the L1d file: electron limits 0.5 0.6 0.7 0.8 1.0 2.4 8.0 MeV, so
    # e-fl-00 = 500-600 keV and e-fl-01 = 600-700 keV.
    CHANNELS: tuple = (("500-600 keV", "e-fl-00"),
                       ("600-700 keV", "e-fl-01"))

    # ---- local data ---------------------------------------------------------
    # Folder with the manually downloaded files: PROBAV_DIR/YYYYMM/<file>
    PROBAV_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/PROBAV_EPT"
    PRINT_HEADER: bool = True               # print the header of the first file read

    # ---- quality control ----------------------------------------------------
    # Samples with e-Chi2 >= CHI2_MAX are discarded (None = no chi2 cut).  The
    # chi2 percentiles are printed so you can tune it.  NOTE: more than half of
    # the samples have chi2 = 0 (they pass); the cut removes the huge tail.
    CHI2_MAX: Optional[float] = 10.0
    # Keep only samples whose FLAG is in this tuple (None = keep all).  The
    # FLAG values present are printed on every run.
    FLAG_OK: Optional[tuple] = None
    # Mask the quantized floor flux: the most frequent flux value of a channel
    # (e.g. 165.0) when it is shared by more than FLOOR_FRAC of the valid
    # samples and is <= the channel median.  Everything <= that value -> NaN.
    MASK_FLOOR: bool = True
    FLOOR_FRAC: float = 0.01
    # Keep only samples whose local pitch angle (folded to 0-90 deg) is inside
    # (min, max).  None = keep all.  L* below is computed for LOCALLY MIRRORING
    # particles (see LSTAR_ALPHA_DEG), so (60, 90) keeps the consistent samples.
    PA_RANGE: Optional[tuple] = None

    # ---- time binning / DataFrame -------------------------------------------
    BIN_S: int = 60                         # seconds; flux = median, position = mean

    # ---- L / L* -------------------------------------------------------------
    # Which L goes on the y axis:
    #   "LM"    McIlwain L from the IRBEM call below (valid almost everywhere)
    #   "LSTAR" Roederer L* (needs a closed drift shell: sparse at LEO)
    #   "LI"    L-shell column 'LI' of the EPT file itself
    L_AXIS: str = "LM"
    LSTAR_FIELD: str = "EXTERNAL"           # "IGRF" or "EXTERNAL" (as in global_field_map)
    EXTERNAL_MODEL: str = "T05"
    # Local pitch angle used in IRBEM.  IRBEM takes ONE list of pitch angles for
    # all points, so a per-sample pitch angle is not possible in one call; 90 deg
    # = particles mirroring at the satellite, the natural choice for a LEO
    # detector (L is then the shell through the spacecraft position).
    LSTAR_ALPHA_DEG: float = 90.0
    CHUNK: int = 240                        # points per IRBEM call (= cache unit)
    QD_DIR: str = "QinDenton"
    CACHE_DIR: str = ".map_cache"

    # ---- plot ---------------------------------------------------------------
    PLOT_MODE: str = "SCATTER"              # "SCATTER" (each 60-s sample) or "GRID"
    SCATTER_S: float = 8.0                  # marker size for SCATTER
    TIME_BIN_H: float = 1.0                 # GRID: hours per column
    L_MIN: float = 1.5
    L_MAX: float = 6.0
    L_BIN: float = 0.2                      # GRID: L bin
    L_CONTAM_LINE: Optional[float] = 2.0    # dashed line: proton contamination below (None = off)
    CMAP: str = "jet"
    VMIN: Optional[float] = None            # None = 1st percentile of each panel
    VMAX: Optional[float] = None            # None = 99.5th percentile of each panel
    OUTPUT_DIR: str = "figures"
    OUTPUT: str = ""                        # empty = automatic name
    SAVE_CSV: bool = True                   # also save the DataFrame
    DIAG: bool = True                       # also save the validity map (lon x lat)
    DPI: int = 200
    SHOW: bool = True


def ch_name(label):
    """'500-600 keV' -> 'flux_500_600keV' (DataFrame column name)."""
    return "flux_" + label.replace(" ", "").replace("-", "_")


def axis_info(cfg, field_label):
    """(DataFrame column, y-axis label, tag for the title) of cfg.L_AXIS."""
    key = str(cfg.L_AXIS).strip().upper()
    if key == "LM":
        return "L_m", "L (McIlwain)", f"L: McIlwain, {field_label}, alpha={cfg.LSTAR_ALPHA_DEG:g} deg"
    if key == "LSTAR":
        return "L_star", "L*", f"L*: {field_label}, alpha={cfg.LSTAR_ALPHA_DEG:g} deg"
    if key == "LI":
        return "L_file", "L (EPT file, LI)", "L: column LI of the EPT file"
    raise ValueError(f"L_AXIS must be 'LM', 'LSTAR' or 'LI' (got {cfg.L_AXIS!r}).")


#%%
# =============================================================================
# SECTION 2 - FIND AND READ PROBA-V/EPT L1d FILES (local)
# =============================================================================
def get_day_file(cfg, day):
    """Local path of the L1d file of `day` (gz or plain text), or None."""
    base = Path(cfg.PROBAV_DIR).expanduser()
    name = f"PROBAV_EPT_{day:%Y%m%d}_L1d.dat"
    for folder in (base / f"{day:%Y%m}", base):
        for cand in (folder / (name + ".gz"), folder / name):
            if cand.exists() and cand.stat().st_size > 0:
                return cand
    warnings.warn(f"{day:%Y-%m-%d}: file '{name}[.gz]' not found in "
                  f"'{base / f'{day:%Y%m}'}': day skipped.")
    return None


_HEADER_PRINTED = False


def read_ept_file(path, cfg):
    """
    Read one EPT L1d file.  The header line (column names) is found by looking
    for 'e-fl-00', so a different number of comment lines does not matter.
    Returns a DataFrame with: time, flag, chi2, flux columns of cfg.CHANNELS,
    pitch, rad_km, lon, lat, LI (L-shell of the file; NaN where 0 = not computed).
    """
    global _HEADER_PRINTED
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        lines = fh.read().splitlines()
    names = None
    hdr = None
    for i, ln in enumerate(lines[:200]):
        toks = ln.replace("#", " ").split()
        if "e-fl-00" in toks:
            names, hdr = toks, i
            break
    if names is None:
        raise ValueError(f"'{path}': no header line with 'e-fl-00' in the first 200 lines. "
                         "First lines:\n" + "\n".join(lines[:30]))
    if cfg.PRINT_HEADER and not _HEADER_PRINTED:
        print(f"--- header of {Path(path).name} (lines before the column names) ---")
        print("\n".join(lines[:hdr + 1]))
        print("--- end of header ---")
        _HEADER_PRINTED = True

    rows = [ln for ln in lines[hdr + 1:] if ln.strip() and not ln.lstrip().startswith("#")]
    if not rows:
        raise ValueError(f"'{path}' has no data rows.")
    if len(rows[0].split()) != len(names):
        raise ValueError(f"'{path}': {len(names)} column names but {len(rows[0].split())} "
                         "values in the first data row.")
    d = pd.read_csv(io.StringIO("\n".join(rows)), sep=r"\s+", header=None, names=names)

    need = ["Y", "M", "D", "H", "MI", "S", "mS", "e-Chi2", "Pitch", "Rad", "Long", "Lat"]
    need += [c for _, c in cfg.CHANNELS]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise KeyError(f"'{path}' lacks the columns {missing}.  Available: {list(d.columns)}")

    t = pd.to_datetime(pd.DataFrame({"year": d["Y"], "month": d["M"], "day": d["D"],
                                     "hour": d["H"], "minute": d["MI"], "second": d["S"]}))
    t = t + pd.to_timedelta(d["mS"], unit="ms")
    out = pd.DataFrame({"time": t, "chi2": d["e-Chi2"], "pitch": d["Pitch"],
                        "rad_km": d["Rad"], "lon": d["Long"], "lat": d["Lat"]})
    out["flag"] = d["FLAG"] if "FLAG" in d.columns else 0
    if "LI" in d.columns:                                   # 0 = not calculated
        out["LI"] = d["LI"].astype(float).where(d["LI"] > 0)
    else:
        out["LI"] = np.nan
    for _, col in cfg.CHANNELS:
        out[col] = d[col].astype(float)
    return out


def load_proba_v(cfg):
    """Read all days of [START, END) from the local folder."""
    first = datetime(cfg.START.year, cfg.START.month, cfg.START.day)
    last = cfg.END - timedelta(seconds=1)
    last = datetime(last.year, last.month, last.day)
    frames = []
    day = first
    while day <= last:
        path = get_day_file(cfg, day)
        if path is not None:
            try:
                frames.append(read_ept_file(path, cfg))
                print(f"  {day:%Y-%m-%d}: {len(frames[-1])} samples read  ({path.name})")
            except Exception as err:
                warnings.warn(f"{day:%Y-%m-%d}: could not read '{path}' ({type(err).__name__}: {err})")
        day += timedelta(days=1)
    if not frames:
        raise RuntimeError(f"No PROBA-V/EPT data could be read from '{cfg.PROBAV_DIR}' "
                           "(see the warnings above).")
    return pd.concat(frames, ignore_index=True)


#%%
# =============================================================================
# SECTION 3 - CLEAN AND BIN  ->  DataFrame
# =============================================================================
def mask_quantized_floor(df, cfg):
    """
    Detect and mask the quantized floor of each channel: the most frequent
    flux value (identical in many samples = one-count level / unfolding floor),
    not real flux.  Prints the 3 most frequent values of each channel.
    """
    for lab, c in cfg.CHANNELS:
        v = df[c].dropna()
        if v.empty:
            continue
        vc = v.round(3).value_counts()
        top, frac = float(vc.index[0]), float(vc.iloc[0]) / len(v)
        med = float(v.median())
        common = {float(k): int(n) for k, n in vc.head(3).items()}
        print(f"  {lab}: most frequent fluxes {common}  (top = {100 * frac:.1f}% of "
              f"{len(v)} valid samples, median = {med:.4g})")
        if cfg.MASK_FLOOR and frac > cfg.FLOOR_FRAC and top <= med:
            sel = df[c] <= top * (1.0 + 1e-6)
            print(f"    -> floor {top:g} detected: {int(sel.sum())} samples <= floor masked")
            df.loc[sel, c] = np.nan
    return df


def bin_proba_v(raw, cfg):
    """
    Quality mask + time binning.  Returns a DataFrame indexed by the CENTER of
    each time bin with columns: one flux column per channel (median of the bin),
    pitch_deg, lat, lon, rad_Re, L_file (means/medians of the bin), n_samples.
    """
    df = raw[(raw["time"] >= cfg.START) & (raw["time"] < cfg.END)].copy()
    if df.empty:
        raise RuntimeError("No samples inside [START, END).")
    flux_cols = [c for _, c in cfg.CHANNELS]

    # radius: geocentric km (expected ~7190 km at 820 km altitude).  If the
    # numbers look like an altitude, add the Earth radius.
    if np.nanmedian(df["rad_km"]) < 3000.0:
        warnings.warn("'Rad' looks like an altitude (< 3000 km): adding the Earth radius.")
        df["rad_km"] = df["rad_km"] + RE_KM
    print(f"  median geocentric radius = {np.nanmedian(df['rad_km']):.0f} km")

    # FLAG
    fl = df["flag"].value_counts().head(8).to_dict()
    print(f"  FLAG values (value: count) = {fl}")
    if cfg.FLAG_OK is not None:
        bad = ~df["flag"].isin(cfg.FLAG_OK)
        df.loc[bad, flux_cols] = np.nan
        print(f"  FLAG not in {tuple(cfg.FLAG_OK)}: {int(bad.sum())} samples masked")

    # chi2
    q = np.nanpercentile(df["chi2"], [50, 90, 99])
    print(f"  e-Chi2 percentiles 50/90/99 = {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}")
    if cfg.CHI2_MAX is not None:
        bad = ~(df["chi2"] < cfg.CHI2_MAX)
        df.loc[bad, flux_cols] = np.nan
        print(f"  chi2 >= {cfg.CHI2_MAX}: {int(bad.sum())} samples masked")

    # zero / negative (= filtered out in the file) / fill -> NaN, then the floor
    for c in flux_cols:
        df.loc[~(df[c] > 0), c] = np.nan
    df = mask_quantized_floor(df, cfg)

    p = df["pitch"].to_numpy(float)
    p = np.where((p >= 0) & (p <= 180), p, np.nan)
    df["pa"] = np.where(p > 90, 180 - p, p)         # fold to 0-90 deg
    if cfg.PA_RANGE is not None:
        lo, hi = cfg.PA_RANGE
        df = df[(df["pa"] >= lo) & (df["pa"] <= hi)]
        print(f"  pitch-angle cut {lo}-{hi} deg: {len(df)} samples kept")

    df["tbin"] = df["time"].dt.floor(f"{int(cfg.BIN_S)}s")
    lonr = np.deg2rad(df["lon"])
    df["lx"], df["ly"] = np.cos(lonr), np.sin(lonr)  # circular mean of longitude
    g = df.groupby("tbin")
    out = pd.DataFrame({ch_name(lab): g[col].median() for lab, col in cfg.CHANNELS})
    out["pitch_deg"] = g["pa"].mean()
    out["lat"] = g["lat"].mean()
    out["lon"] = np.rad2deg(np.arctan2(g["ly"].mean(), g["lx"].mean()))
    out["rad_Re"] = g["rad_km"].mean() / RE_KM
    out["L_file"] = g["LI"].median()
    out["n_samples"] = g.size()
    out.index = out.index + pd.Timedelta(seconds=cfg.BIN_S / 2.0)
    out.index.name = "time"
    fcols = [ch_name(lab) for lab, _ in cfg.CHANNELS]
    out = out.dropna(subset=fcols, how="all")
    out = out.dropna(subset=["lat", "lon", "rad_Re"])
    print(f"  DataFrame: {len(out)} time bins of {cfg.BIN_S} s")
    return out


#%%
# =============================================================================
# SECTION 4 - Lm AND L* ALONG THE PROBA-V ORBIT
# =============================================================================
def add_lstar(df, cfg, mcfg):
    """
    Add the columns 'L_star' and 'L_m' to `df`.  IRBEM get_Lstar is called in
    chunks of cfg.CHUNK points, each chunk cached on disk (an interrupted run
    resumes).  Same field as Layer B of global_field_map.py:
        LSTAR_FIELD = 'IGRF'     -> extMag '0'
        LSTAR_FIELD = 'EXTERNAL' -> IGRF + EXTERNAL_MODEL (Qin-Denton drivers)
    L_star: NaN where IRBEM finds no closed drift shell (drift loss cone, open
            field lines...).  Expected for most of a LEO orbit at alpha = 90.
    L_m   : McIlwain L returned by the same call; it does not need a closed
            drift shell, so it is valid on a much larger part of the orbit.
    """
    ext = lstar_ext_model(mcfg)
    irb, spc, spt = _irbem()
    n = len(df)
    t = df.index.to_pydatetime()
    xyz = np.column_stack([df["rad_Re"].to_numpy(float),
                           df["lat"].to_numpy(float),
                           df["lon"].to_numpy(float)])          # GEO spherical: r, lat, lon
    L = np.full((n, 2), np.nan)                                 # columns: L*, Lm
    n_chunks = int(np.ceil(n / cfg.CHUNK))
    t_start = time.time()
    print(f"Computing L*/Lm ({lstar_field_label(mcfg)}, alpha = {cfg.LSTAR_ALPHA_DEG:g} deg) "
          f"for {n} points in {n_chunks} chunks of {cfg.CHUNK}...")

    for k, i0 in enumerate(range(0, n, cfg.CHUNK)):
        sl = slice(i0, min(n, i0 + cfg.CHUNK))
        # kind changed to *_v2: the cache of v1 holds only L* (1-D arrays)
        key = dict(kind="probav_lstar_v2", t0=t[sl][0].isoformat(), n=int(sl.stop - sl.start),
                   ext=str(ext), alpha=float(cfg.LSTAR_ALPHA_DEG),
                   h=hashlib.sha1(np.round(xyz[sl], 4).tobytes()).hexdigest())

        def _calc(sl=sl):
            ticks = spt.Ticktock(list(t[sl]), "UTC")
            loci = spc.Coords(xyz[sl], "GEO", "sph", units=["Re", "deg", "deg"], ticks=ticks)
            omnivals = get_omnivals(mcfg, ticks, ext)
            out = irb.get_Lstar(ticks, loci, alpha=[cfg.LSTAR_ALPHA_DEG],
                                extMag=ext, omnivals=omnivals)
            cols = []
            for name in ("Lstar", "Lm"):
                if name in out:
                    v = np.asarray(out[name], dtype=float)
                    if v.ndim > 1:
                        v = v[:, 0]
                else:
                    warnings.warn(f"IRBEM output has no '{name}' key; keys = {list(out.keys())}")
                    v = np.full(sl.stop - sl.start, np.nan)
                v = v.copy()
                v[(v <= 0) | (v > 50) | ~np.isfinite(v)] = np.nan   # IRBEM fill = -1e31
                cols.append(v)
            return np.column_stack(cols)

        try:
            L[sl] = disk_cache(mcfg, key, _calc)
        except Exception as err:
            warnings.warn(f"L* chunk {k + 1}/{n_chunks} failed ({type(err).__name__}: {err}); "
                          "NaN for these points.")
        el = time.time() - t_start
        print(f"  chunk {k + 1}/{n_chunks} done, {el:.0f} s elapsed", flush=True)

    out = df.copy()
    out["L_star"] = L[:, 0]
    out["L_m"] = L[:, 1]
    n_s, n_m = int(np.isfinite(L[:, 0]).sum()), int(np.isfinite(L[:, 1]).sum())
    print(f"  L* valid for {n_s} of {n} points ({100 * n_s / max(n, 1):.0f}%)")
    print(f"  Lm valid for {n_m} of {n} points ({100 * n_m / max(n, 1):.0f}%)")
    if n_m == 0 and str(cfg.L_AXIS).upper() == "LM":
        warnings.warn("Lm is NaN everywhere: use --l-axis LI (L from the EPT file).")
    return out


#%%
# =============================================================================
# SECTION 5 - PLOT
# =============================================================================
def grid_L_time(df, col, ycol, cfg):
    """Median of `col` in (L, time) cells.  Returns edges_t [datetime], edges_L, Z[nL, nT]."""
    step_s = cfg.TIME_BIN_H * 3600.0
    n_t = int(np.ceil((cfg.END - cfg.START).total_seconds() / step_s))
    edges_t = [cfg.START + timedelta(seconds=k * step_s) for k in range(n_t + 1)]
    edges_L = np.arange(cfg.L_MIN, cfg.L_MAX + 1e-9, cfg.L_BIN)
    n_L = len(edges_L) - 1

    secs = np.asarray((df.index - cfg.START).total_seconds(), dtype=float)
    ti = np.floor(secs / step_s).astype(int)
    li = np.floor((df[ycol].to_numpy(float) - cfg.L_MIN) / cfg.L_BIN)
    f = df[col].to_numpy(float)
    ok = np.isfinite(li) & np.isfinite(f) & (ti >= 0) & (ti < n_t)
    li = np.where(ok, li, -1).astype(int)
    ok &= (li >= 0) & (li < n_L)

    Z = np.full((n_L, n_t), np.nan)
    if ok.any():
        med = pd.DataFrame({"li": li[ok], "ti": ti[ok], "f": f[ok]}).groupby(["li", "ti"])["f"].median()
        Z[med.index.get_level_values(0), med.index.get_level_values(1)] = med.to_numpy()
    return edges_t, edges_L, Z


def plot_L_time(df, cfg, field_label, title):
    """Stacked panels: x = time, y = L (or L*), color = flux (log scale)."""
    ycol, ylabel, tag = axis_info(cfg, field_label)
    mode = str(cfg.PLOT_MODE).strip().upper()
    if mode not in ("SCATTER", "GRID"):
        raise ValueError(f"PLOT_MODE must be 'SCATTER' or 'GRID' (got {cfg.PLOT_MODE!r}).")
    n = len(cfg.CHANNELS)
    fig, axes = plt.subplots(n, 1, figsize=(13, 3.6 * n), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap(cfg.CMAP).copy()
    cmap.set_bad("0.88")

    for ax, (label, _col) in zip(axes, cfg.CHANNELS):
        fcol = ch_name(label)
        d = df[[ycol, fcol]].dropna()
        d = d[(d[ycol] >= cfg.L_MIN) & (d[ycol] <= cfg.L_MAX)]
        ax.set_facecolor("0.93" if mode == "SCATTER" else "0.88")
        if d.empty:
            warnings.warn(f"{label}: no valid ({ycol}, flux) point to plot.")
            ax.set_title(f"{label}  (no data)", loc="left")
            continue
        fin = d[fcol].to_numpy(float)
        vmin = cfg.VMIN if cfg.VMIN is not None else np.nanpercentile(fin, 1)
        vmax = cfg.VMAX if cfg.VMAX is not None else np.nanpercentile(fin, 99.5)
        if not vmax > vmin:
            vmin, vmax = fin.min() / 2, fin.max() * 2
        norm = LogNorm(vmin=vmin, vmax=vmax)

        if mode == "SCATTER":
            x = mdates.date2num(d.index.to_pydatetime())
            pc = ax.scatter(x, d[ycol].to_numpy(float), c=fin, s=cfg.SCATTER_S, cmap=cmap,
                            norm=norm, linewidths=0, rasterized=True)
        else:
            edges_t, edges_L, Z = grid_L_time(df, fcol, ycol, cfg)
            x = mdates.date2num(edges_t)
            pc = ax.pcolormesh(x, edges_L, np.ma.masked_invalid(Z), cmap=cmap,
                               norm=norm, shading="flat")
        cb = fig.colorbar(pc, ax=ax, pad=0.01)
        cb.set_label("Electron flux  [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$]")
        if cfg.L_CONTAM_LINE is not None and cfg.L_MIN < cfg.L_CONTAM_LINE < cfg.L_MAX:
            ax.axhline(cfg.L_CONTAM_LINE, color="k", ls="--", lw=0.8)
            ax.text(0.995, (cfg.L_CONTAM_LINE - cfg.L_MIN) / (cfg.L_MAX - cfg.L_MIN) - 0.02,
                    "below: likely proton contamination", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8)
        ax.set_ylim(cfg.L_MIN, cfg.L_MAX)
        ax.set_ylabel(ylabel)
        ax.set_title(f"PROBA-V/EPT  {label}   (N = {len(d)} bins of {cfg.BIN_S} s)",
                     loc="left", fontsize=11)
        ax.grid(alpha=0.25, lw=0.4)

    axes[-1].xaxis_date()
    loc = mdates.AutoDateLocator()
    axes[-1].xaxis.set_major_locator(loc)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    axes[-1].set_xlim(mdates.date2num(cfg.START), mdates.date2num(cfg.END))
    axes[-1].set_xlabel("UTC")
    extra = (f"{cfg.TIME_BIN_H:g} h x {cfg.L_BIN:g} L bins" if mode == "GRID"
             else f"{cfg.BIN_S:g}-s samples")
    fig.suptitle(f"{title}   |   {tag}   |   {extra}", fontsize=12)
    return fig


def plot_validity(df, cfg, field_label):
    """Diagnostic: where (lon x lat) are L* and Lm valid or NaN."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True, constrained_layout=True)
    for ax, (col, name) in zip(axes, (("L_star", "L*"), ("L_m", "Lm"))):
        ok = df[col].notna()
        ax.scatter(df["lon"][~ok], df["lat"][~ok], s=5, c="0.7", linewidths=0,
                   label=f"{name} NaN ({int((~ok).sum())})")
        ax.scatter(df["lon"][ok], df["lat"][ok], s=5, c="tab:red", linewidths=0,
                   label=f"{name} valid ({int(ok.sum())})")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("Geographic longitude [deg]")
        ax.set_title(f"{name} validity along the PROBA-V orbit", loc="left", fontsize=11)
        ax.grid(alpha=0.3, lw=0.4)
        ax.legend(loc="lower left", markerscale=3, fontsize=9)
    axes[0].set_ylabel("Geographic latitude [deg]")
    fig.suptitle(f"{field_label}, alpha = {cfg.LSTAR_ALPHA_DEG:g} deg   |   "
                 f"{cfg.START:%Y-%m-%d} to {cfg.END:%Y-%m-%d}", fontsize=12)
    return fig


#%%
# =============================================================================
# SECTION 6 - MAIN
# =============================================================================
def parse_args(cfg):
    p = argparse.ArgumentParser(description="PROBA-V/EPT electron flux in L-time")
    p.add_argument("--start", help="UTC, e.g. 2015-06-22 or 2015-06-22T06:00")
    p.add_argument("--end", help="UTC (exclusive)")
    p.add_argument("--data-dir", help="folder with the EPT L1d files (PROBAV_DIR)")
    p.add_argument("--l-axis", help="LM (McIlwain L, default), LSTAR or LI (EPT file)")
    p.add_argument("--plot-mode", help="SCATTER or GRID")
    p.add_argument("--chi2-max", type=float, help="discard samples with e-Chi2 >= this value")
    p.add_argument("--lstar-field", help="IGRF or EXTERNAL")
    p.add_argument("--model", help="external field model (T89, T96, T01, T01STORM, T05)")
    p.add_argument("--bin-s", type=int, help="time bin of the DataFrame, seconds")
    p.add_argument("--output", help="output file name")
    p.add_argument("--no-diag", action="store_true", help="do not make the validity map")
    p.add_argument("--no-show", action="store_true", help="do not open the figure window")
    a, _unknown = p.parse_known_args()      # ignores extra args (Jupyter/Spyder)
    if a.start:
        cfg = replace(cfg, START=datetime.fromisoformat(a.start))
    if a.end:
        cfg = replace(cfg, END=datetime.fromisoformat(a.end))
    if a.data_dir:
        cfg = replace(cfg, PROBAV_DIR=a.data_dir)
    if a.l_axis:
        cfg = replace(cfg, L_AXIS=a.l_axis.strip().upper())
    if a.plot_mode:
        cfg = replace(cfg, PLOT_MODE=a.plot_mode.strip().upper())
    if a.chi2_max is not None:
        cfg = replace(cfg, CHI2_MAX=a.chi2_max)
    if a.lstar_field:
        cfg = replace(cfg, LSTAR_FIELD=a.lstar_field.strip().upper())
    if a.model:
        cfg = replace(cfg, EXTERNAL_MODEL=a.model.strip().upper())
    if a.bin_s:
        cfg = replace(cfg, BIN_S=a.bin_s)
    if a.output:
        cfg = replace(cfg, OUTPUT=a.output)
    if a.no_diag:
        cfg = replace(cfg, DIAG=False)
    if a.no_show:
        cfg = replace(cfg, SHOW=False)
    return cfg


def main():
    cfg = parse_args(Config())
    mcfg = MapConfig(EXTERNAL_MODEL=cfg.EXTERNAL_MODEL, LSTAR_FIELD=cfg.LSTAR_FIELD,
                     QD_DIR=cfg.QD_DIR, CACHE_DIR=cfg.CACHE_DIR)
    lstar_ext_model(mcfg)                   # validates LSTAR_FIELD before any work
    field_label = lstar_field_label(mcfg)
    axis_info(cfg, field_label)             # validates L_AXIS before any work

    print(f"PROBA-V/EPT | {cfg.START:%Y-%m-%d %H:%M} -> {cfg.END:%Y-%m-%d %H:%M} UTC")
    raw = load_proba_v(cfg)
    df = bin_proba_v(raw, cfg)
    df = add_lstar(df, cfg, mcfg)

    out_dir = Path(cfg.OUTPUT_DIR).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"probav_ept_{cfg.L_AXIS.lower()}_{cfg.START:%Y%m%d}_{cfg.END:%Y%m%d}"
    if cfg.SAVE_CSV:
        csv_path = out_dir / f"{stem}.csv"
        df.to_csv(csv_path)
        print(f"DataFrame saved: {csv_path.resolve()}")
    print(df.head())

    if cfg.DIAG:
        figd = plot_validity(df, cfg, field_label)
        diag_path = out_dir / f"{stem}_validity.png"
        figd.savefig(diag_path, dpi=cfg.DPI, bbox_inches="tight")
        print(f"Validity map saved: {diag_path.resolve()}")

    fig = plot_L_time(df, cfg, field_label,
                      f"{cfg.START:%Y-%m-%d} to {cfg.END:%Y-%m-%d}")
    fig_path = out_dir / (cfg.OUTPUT or f"{stem}.png")
    fig.savefig(fig_path, dpi=cfg.DPI, bbox_inches="tight")
    print(f"Figure saved successfully: {fig_path.resolve()}")
    if cfg.SHOW:
        plt.show()
    return df


if __name__ == "__main__":
    main()

# %%