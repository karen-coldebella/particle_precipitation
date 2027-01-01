#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
proba_v_lstar_time.py   (v3)
============================
L*-time spectrogram of PROBA-V/EPT electron flux, two panels:

    panel 1: 500-600 keV      panel 2: 600-700 keV
    x = time (UTC)   y = L* (default; or Lm / L of the file)
                     color = differential electron flux [1/(s cm2 sr MeV)]

What changed with respect to v2 (and why)
-----------------------------------------
    * The default y axis is again L* (Config.L_AXIS = "LSTAR").
    * v2 computed L* at the SPACECRAFT position with alpha = 90 deg LOCAL.  At
      ~820 km those particles are in the drift loss cone almost everywhere
      outside the SAA, so IRBEM found no closed drift shell and L* was NaN for
      most of the orbit (v1/v2: ~30 % of the points).
    * v3 (Config.LSTAR_METHOD = "EQUATORIAL", default) follows the standard
      approach for LEO data: the field line through the spacecraft is traced
      to the magnetic equator (IRBEM find_magequator) and L* is computed at
      that equatorial point for equatorially mirroring particles
      (alpha = LSTAR_ALPHA_DEG = 90 deg).  That is the L* of the drift shell
      that the field line belongs to, and it is defined wherever the field line
      is closed, i.e. on most of the orbit and not only in the SAA.
      "LOCAL" gives the old behaviour (alpha at the spacecraft, sparse L*).
    * The IRBEM cache key was changed (probav_lstar_v3), so old caches are not
      reused (they hold the other definition of L*).

Pipeline
--------
    1. read the EPT L1d daily files already saved in Config.PROBAV_DIR,
    2. quality-mask, bin in time (Config.BIN_S) -> pandas DataFrame,
    3. compute L* and Lm along the PROBA-V orbit with IRBEM (same machinery,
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
    * L* (EQUATORIAL) is a property of the field line / drift shell of
      equatorially mirroring particles.  The EPT sees particles with a given
      LOCAL pitch angle, so the flux at fixed L* still depends on longitude
      (SAA) and hemisphere: do not read the plot as an equatorial flux.
    * EPT electron channels below L ~ 2 (inner belt / SAA) are very likely
      contaminated by energetic protons (the e-Chi2 99th percentile is huge).
      A dashed line marks L_CONTAM_LINE; treat the flux below it with care.

Usage
-----
    python proba_v_lstar_time.py
    python proba_v_lstar_time.py --start 2015-06-22 --end 2015-06-24
    python proba_v_lstar_time.py --data-dir /other/folder/PROBAV_EPT
    python proba_v_lstar_time.py --lstar-method LOCAL        # old (sparse) L*
    python proba_v_lstar_time.py --l-axis LM                 # McIlwain L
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
from probav_download import get_file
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
    # (min, max).  None = keep all.  With LSTAR_METHOD = "LOCAL" the L* below is
    # computed for LOCALLY MIRRORING particles, so (60, 90) keeps the consistent
    # samples.  With "EQUATORIAL" no cut is needed for consistency.
    PA_RANGE: Optional[tuple] = None

    # ---- time binning / DataFrame -------------------------------------------
    BIN_S: int = 60                         # seconds; flux = median, position = mean

    # ---- L / L* -------------------------------------------------------------
    # Which L goes on the y axis:
    #   "LSTAR" Roederer L* (default)
    #   "LM"    McIlwain L from the same IRBEM call
    #   "LI"    L-shell column 'LI' of the EPT file itself
    L_AXIS: str = "LSTAR"
    LSTAR_FIELD: str = "EXTERNAL"           # "IGRF" or "EXTERNAL" (as in global_field_map)
    EXTERNAL_MODEL: str = "T05"
    # How L*/Lm are computed:
    #   "EQUATORIAL" trace the field line through the spacecraft to the magnetic
    #                equator and compute L* there for particles with equatorial
    #                pitch angle LSTAR_ALPHA_DEG.  Valid on (almost) every closed
    #                field line -> dense L* along the LEO orbit.
    #   "LOCAL"      compute L* at the spacecraft with LOCAL pitch angle
    #                LSTAR_ALPHA_DEG.  At LEO most points are in the drift loss
    #                cone and L* is NaN (sparse).
    LSTAR_METHOD: str = "EQUATORIAL"
    # Pitch angle given to IRBEM (equatorial for "EQUATORIAL", local for "LOCAL").
    # 90 deg = particles mirroring at the equator / at the spacecraft.
    LSTAR_ALPHA_DEG: float = 90.0
    CHUNK: int = 240                        # points per IRBEM call (= cache unit)
    QD_DIR: str = "QinDenton"
    CACHE_DIR: str = ".map_cache"

    # ---- plot ---------------------------------------------------------------
    PLOT_MODE: str = "SCATTER"              # "SCATTER" (each 60-s sample) or "GRID"
    SCATTER_S: float = 8.0                  # marker size for SCATTER
    TIME_BIN_H: float = 1.0                 # GRID: hours per column
    L_MIN: float = 1.0
    L_MAX: float = 6.0
    L_BIN: float = 0.1                      # GRID: L bin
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


def method_key(cfg):
    """Validated, upper-case LSTAR_METHOD."""
    key = str(cfg.LSTAR_METHOD).strip().upper()
    if key not in ("EQUATORIAL", "LOCAL"):
        raise ValueError(f"LSTAR_METHOD must be 'EQUATORIAL' or 'LOCAL' (got {cfg.LSTAR_METHOD!r}).")
    return key


def axis_info(cfg, field_label):
    """(DataFrame column, y-axis label, tag for the title) of cfg.L_AXIS."""
    key = str(cfg.L_AXIS).strip().upper()
    alpha_txt = (f"alpha_eq={cfg.LSTAR_ALPHA_DEG:g} deg" if method_key(cfg) == "EQUATORIAL"
                 else f"alpha_local={cfg.LSTAR_ALPHA_DEG:g} deg")
    if key == "LM":
        return "L_m", "L (McIlwain)", f"L: McIlwain, {field_label}, {alpha_txt}"
    if key == "LSTAR":
        return "L_star", "L*", f"L*: {field_label}, {alpha_txt}"
    if key == "LI":
        return "L_file", "L (EPT file, LI)", "L: column LI of the EPT file"
    raise ValueError(f"L_AXIS must be 'LSTAR', 'LM' or 'LI' (got {cfg.L_AXIS!r}).")


#%%
# =============================================================================
# SECTION 2 - FIND AND READ PROBA-V/EPT L1d FILES (local)
# =============================================================================
def get_day_file(cfg, day):
    """
    Path of the L1d file of `day` (gz or plain text), or None (day skipped).
    Looks in PROBAV_DIR, then in the Google Drive folder; if it is in neither, it
    is downloaded from the ESA portal (see probav_download.py).
    """
    base = Path(cfg.PROBAV_DIR).expanduser()
    name = f"PROBAV_EPT_{day:%Y%m%d}_L1d.dat"
    for folder in (base / f"{day:%Y%m}", base):
        for cand in (folder / (name + ".gz"), folder / name):
            if cand.exists() and cand.stat().st_size > 0:
                return cand
    return get_file(day)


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
# SECTION 4 - L* AND Lm ALONG THE PROBA-V ORBIT
# =============================================================================
def magnetic_equator_coords(irb, spc, ticks, loci, ext, omnivals, n):
    """
    Trace the field line through each spacecraft position to the magnetic
    equator (IRBEM find_magequator) and return
        (Coords of the equatorial points [GEO, cartesian, Re], bad[n] bool).
    `bad` marks points where IRBEM returned no equator (open field line, fill
    value -1e31, point inside the Earth...).  Those rows hold a harmless dummy
    position so that the following get_Lstar call can still run for the chunk;
    the caller sets their results to NaN.
    """
    eq = irb.find_magequator(ticks, loci, extMag=ext, omnivals=omnivals)
    # spacepy returns {'Bmin': array(n), 'loci': Coords (GEO, cartesian, Re)};
    # bad points are already NaN.  Older/other versions may use another key.
    key = next((k for k in ("loci", "XGEO", "xGEO", "GEO") if k in eq), None)
    if key is None:
        raise KeyError(f"find_magequator: no equator-position key in output; keys = {list(eq.keys())}")
    pos = eq[key]
    x = np.asarray(getattr(pos, "data", pos), dtype=float)   # Coords -> ndarray
    if x.ndim == 1:
        x = x.reshape(-1, 3)
    if x.shape != (n, 3) and x.shape == (3, n):
        x = x.T
    if x.shape != (n, 3):
        raise ValueError(f"find_magequator['{key}'] has shape {x.shape}, expected ({n}, 3).")
    bad = (~np.isfinite(x).all(axis=1)
           | (np.abs(x) > 1e10).any(axis=1)             # IRBEM fill = -1e31
           | (np.linalg.norm(np.nan_to_num(x), axis=1) < 1.0))
    x = np.where(bad[:, None], np.array([[4.0, 0.0, 0.0]]), x)
    coords = spc.Coords(x, "GEO", "car", units=["Re", "Re", "Re"], ticks=ticks)
    return coords, bad


def add_lstar(df, cfg, mcfg):
    """
    Add the columns 'L_star' and 'L_m' to `df`.  IRBEM get_Lstar is called in
    chunks of cfg.CHUNK points, each chunk cached on disk (an interrupted run
    resumes).  Same field as Layer B of global_field_map.py:
        LSTAR_FIELD = 'IGRF'     -> extMag '0'
        LSTAR_FIELD = 'EXTERNAL' -> IGRF + EXTERNAL_MODEL (Qin-Denton drivers)

    LSTAR_METHOD = 'EQUATORIAL' (default)
        1. find_magequator: point where the field line through the spacecraft
           crosses the magnetic equator (minimum |B| along the line);
        2. get_Lstar at that point with alpha = LSTAR_ALPHA_DEG (equatorial
           pitch angle, 90 = equatorially mirroring particles).
        L* is NaN only where the field line is open / the drift shell does not
        close.
    LSTAR_METHOD = 'LOCAL'
        get_Lstar at the spacecraft with the LOCAL pitch angle LSTAR_ALPHA_DEG.
        At LEO most points are in the drift loss cone -> L* NaN (sparse).

    L_m: McIlwain L returned by the same call (same reference point).
    """
    method = method_key(cfg)
    alpha = float(cfg.LSTAR_ALPHA_DEG)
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
    print(f"Computing L*/Lm ({lstar_field_label(mcfg)}, method = {method}, "
          f"alpha = {alpha:g} deg) for {n} points in {n_chunks} chunks of {cfg.CHUNK}...")

    for k, i0 in enumerate(range(0, n, cfg.CHUNK)):
        sl = slice(i0, min(n, i0 + cfg.CHUNK))
        m = sl.stop - sl.start
        # kind changed to *_v3: v1/v2 caches hold L* at the spacecraft only
        key = dict(kind="probav_lstar_v3", method=method, t0=t[sl][0].isoformat(), n=int(m),
                   ext=str(ext), alpha=alpha,
                   h=hashlib.sha1(np.round(xyz[sl], 4).tobytes()).hexdigest())

        def _calc(sl=sl, m=m):
            ticks = spt.Ticktock(list(t[sl]), "UTC")
            loci = spc.Coords(xyz[sl], "GEO", "sph", units=["Re", "deg", "deg"], ticks=ticks)
            omnivals = get_omnivals(mcfg, ticks, ext)
            bad = np.zeros(m, dtype=bool)
            if method == "EQUATORIAL":
                loci_use, bad = magnetic_equator_coords(irb, spc, ticks, loci, ext, omnivals, m)
            else:
                loci_use = loci
            out = irb.get_Lstar(ticks, loci_use, alpha=[alpha],
                                extMag=ext, omnivals=omnivals)
            cols = []
            for name in ("Lstar", "Lm"):
                if name in out:
                    v = np.asarray(out[name], dtype=float)
                    if v.ndim > 1:
                        v = v[:, 0]
                else:
                    warnings.warn(f"IRBEM output has no '{name}' key; keys = {list(out.keys())}")
                    v = np.full(m, np.nan)
                v = v.copy()
                v[(v <= 0) | (v > 50) | ~np.isfinite(v)] = np.nan   # IRBEM fill = -1e31
                v[bad] = np.nan                                      # no magnetic equator found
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
    if n_s == 0 and str(cfg.L_AXIS).upper() == "LSTAR":
        warnings.warn("L* is NaN everywhere (see the warnings above for the IRBEM error): "
                      "try --lstar-field IGRF, or --l-axis LI (L from the EPT file).")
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
    """Stacked panels: x = time, y = L* (or Lm / L of the file), color = flux (log scale)."""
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
    fig.suptitle(f"{field_label}, {method_key(cfg)}, alpha = {cfg.LSTAR_ALPHA_DEG:g} deg   |   "
                 f"{cfg.START:%Y-%m-%d} to {cfg.END:%Y-%m-%d}", fontsize=12)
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
    p.add_argument("--l-axis", help="LSTAR (default), LM (McIlwain L) or LI (EPT file)")
    p.add_argument("--lstar-method", help="EQUATORIAL (default, dense L*) or LOCAL (L* at the "
                                          "spacecraft, sparse at LEO)")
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
    if a.lstar_method:
        cfg = replace(cfg, LSTAR_METHOD=a.lstar_method.strip().upper())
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
    method_key(cfg)                         # validates LSTAR_METHOD before any work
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

# teste vap e proba

#%%

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
proba_v_lstar_time.py   (v4)
============================
L*-time spectrograms of electron flux from PROBA-V/EPT and the Van Allen Probes
(RBSP-A and RBSP-B), plus the SYM-H index, in ONE figure with a shared time axis:

    SYM-H                      (OMNI HRO 1 min, CDAWeb)
    HOPE    10 keV             (RBSP-ECT L3 pitch-angle, electrons)
    MagEIS  50, 100, 300, 500, 700 keV   (RBSP-ECT L3 sectors, electrons)
    PROBA-V 500-600 keV, 600-700 keV     (EPT L1d, local files)

    x = time (UTC)   y = L*   color = differential electron flux
                                      [1/(s cm2 sr MeV)]

What changed with respect to v3
-------------------------------
    * NEW Van Allen Probes panels.  The ECT L3 CDF files are downloaded from SPDF
      (https://spdf.gsfc.nasa.gov/pub/data/rbsp/) the first time and kept in
      Config.RBSP_DIR; later runs read the local copy.  The L* of these panels
      is the one stored in the files (MagEIS: 'L_star'; HOPE: 'L_star_Ele'),
      NOT recomputed here.
    * NEW SYM-H panel from the OMNI HRO 1-min monthly CDF files (CDAWeb),
      downloaded once into Config.OMNI_DIR.
    * The figure is now a stack of panels (one per channel) with the colorbars in
      their own column, so all time axes line up.  Nothing is excluded over the
      SAA: every valid sample of every instrument is plotted.
    * The PROBA-V part (reading, quality control, L* by field-line tracing to the
      magnetic equator) is unchanged from v3.

Van Allen Probes data: what is plotted
--------------------------------------
    * Flux: unidirectional differential flux FEDU, converted from 1/(cm2 s sr keV)
      to 1/(cm2 s sr MeV) (x 1000) so that all panels share the PROBA-V unit.
      MagEIS uses 'FEDU_CORR' (background-corrected) when it exists, otherwise
      'FEDU' (Config.MAGEIS_FLUX_VARS).
    * Energy: the channel whose centroid is nearest to the requested value
      (Config.RBSP_CHANNELS).  The centroid actually used is printed and written in
      the panel title (MagEIS channels are not exactly 50/100/300/500/700 keV;
      HOPE energies are given in eV and are converted to keV).
    * Pitch angle: bins within RBSP_PA_CENTER +/- RBSP_PA_HALF (default 90 +/- 20
      deg) are averaged.  This matches the L* stored in the files, which is for a
      90 deg pitch-angle particle, and the alpha_eq = 90 deg used for PROBA-V.
    * Both probes are plotted in the same panel; the probe is in the CSV.

Caveats (physics)
-----------------
    * L* of the Van Allen files uses IGRF + OP77Q (Olson-Pfitzer 1977 QUIET).  L* of
      PROBA-V uses IGRF + T05 (storm-time, driven by Qin-Denton).  During a storm
      (large |SYM-H|) the quiet model does not include the ring current, so the L*
      of the two missions can differ systematically (a given physical drift shell
      appears at a different L* in each).  Compare the panels qualitatively, and
      use the SYM-H panel to see when the difference should matter most.
    * PROBA-V flux is for the local pitch angle of the EPT look direction and
      depends on longitude (SAA) and hemisphere even at fixed L*.  The Van Allen
      Probes sit near the magnetic equator at apogee, so their ~90 deg flux is an
      equatorial flux.  At perigee they cross the inner belt/SAA region too.
    * EPT electron channels below L* ~ 2 (SAA, inner belt) are likely contaminated
      by energetic protons; a dashed line marks L_CONTAM_LINE on the PROBA-V panels.
    * Data volume: one day of ECT L3 CDF can be tens of MB per probe and
      instrument.  Several days of both probes can exceed 1 GB.

Pipeline (PROBA-V, unchanged)
-----------------------------
    1. read the EPT L1d daily files already saved in Config.PROBAV_DIR,
    2. quality-mask, bin in time (Config.BIN_S) -> pandas DataFrame,
    3. compute L* and Lm along the PROBA-V orbit with IRBEM (same machinery,
       same Qin-Denton drivers and same disk cache as global_field_map.py),
    4. plot.

This file IMPORTS global_field_map.py (put both in the same folder): the drivers
(Qin-Denton / OMNI2), the IRBEM import and the disk cache are reused from there.

PROBA-V data
------------
The EPT L1d files are NOT downloaded by this script.  Download them by hand from
the ESA SWE portal (https://swe.ssa.esa.int/space-radiation -> contributions ->
Center for Space Radiations, UCLouvain/CSR) and save them (gz or not) as

    <PROBAV_DIR>/YYYYMM/PROBAV_EPT_YYYYMMDD_L1d.dat.gz

Extra packages
--------------
    pip install cdflib          (reads the CDF files; spacepy.pycdf also works if
                                 the NASA CDF library is installed)

Usage
-----
    python proba_v_lstar_time.py
    python proba_v_lstar_time.py --start 2015-06-22 --end 2015-06-24
    python proba_v_lstar_time.py --no-rbsp                   # PROBA-V (+ SYM-H) only
    python proba_v_lstar_time.py --no-symh                   # without SYM-H
    python proba_v_lstar_time.py --no-download               # use only local files
    python proba_v_lstar_time.py --rbsp-dir /data/RBSP_ECT --omni-dir /data/OMNI
    python proba_v_lstar_time.py --data-dir /other/folder/PROBAV_EPT
    python proba_v_lstar_time.py --lstar-method LOCAL        # old (sparse) PROBA-V L*
    python proba_v_lstar_time.py --plot-mode GRID --chi2-max 5
    python proba_v_lstar_time.py --lstar-field IGRF          # no external field
    python proba_v_lstar_time.py --lstar-field EXTERNAL --model T05 --bin-s 120

Required packages: numpy, pandas, matplotlib, cdflib, spacepy (with IRBEM), and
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
import re
import time
import urllib.request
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
from probav_download import get_file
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
    END: datetime = datetime(2015, 6, 24)

    # ---- PROBA-V energy channels: (panel label, column of the L1d file) -----
    # Header of the L1d file: electron limits 0.5 0.6 0.7 0.8 1.0 2.4 8.0 MeV, so
    # e-fl-00 = 500-600 keV and e-fl-01 = 600-700 keV.
    CHANNELS: tuple = (("500-600 keV", "e-fl-00"),
                       ("600-700 keV", "e-fl-01"))

    # ---- PROBA-V local data -------------------------------------------------
    # Folder with the manually downloaded files: PROBAV_DIR/YYYYMM/<file>
    PROBAV_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/PROBAV_EPT"
    PRINT_HEADER: bool = True               # print the header of the first file read

    # ---- Van Allen Probes (RBSP-ECT L3, downloaded from SPDF) ---------------
    RBSP_ON: bool = True
    RBSP_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/RBSP_ECT"
    RBSP_PROBES: tuple = ("a", "b")
    # (instrument, nominal energy in keV); one panel each, in this order.
    # Instruments: "HOPE" (L3 pitch-angle, electrons) and "MAGEIS" (L3 sectors).
    RBSP_CHANNELS: tuple = (("HOPE", 10.0),
                            ("MAGEIS", 50.0), ("MAGEIS", 100.0), ("MAGEIS", 300.0),
                            ("MAGEIS", 500.0), ("MAGEIS", 700.0))
    RBSP_PA_CENTER: float = 90.0            # local pitch angle (deg) ...
    RBSP_PA_HALF: float = 20.0              # ... +/- this half-width is averaged
    RBSP_E_TOL: float = 0.35                # max |E_channel - E_requested| / E_requested
    MAGEIS_FLUX_VARS: tuple = ("FEDU_CORR", "FEDU")   # first one present is used
    RBSP_BIN_S: int = 60                    # seconds; flux and L* = median of the bin
    DOWNLOAD: bool = True                   # download missing RBSP / OMNI files

    # ---- SYM-H (OMNI HRO 1 min, CDAWeb) -------------------------------------
    SYMH_ON: bool = True
    OMNI_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/OMNI"

    # ---- quality control (PROBA-V) ------------------------------------------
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
    # (min, max).  None = keep all.  With LSTAR_METHOD = "LOCAL" the L* below is
    # computed for LOCALLY MIRRORING particles, so (60, 90) keeps the consistent
    # samples.  With "EQUATORIAL" no cut is needed for consistency.
    PA_RANGE: Optional[tuple] = None

    # ---- time binning / DataFrame (PROBA-V) ---------------------------------
    BIN_S: int = 60                         # seconds; flux = median, position = mean

    # ---- L / L* (PROBA-V) ---------------------------------------------------
    # Which L goes on the y axis of the PROBA-V panels:
    #   "LSTAR" Roederer L* (default)
    #   "LM"    McIlwain L from the same IRBEM call
    #   "LI"    L-shell column 'LI' of the EPT file itself
    # (the Van Allen panels always use the L* stored in their files)
    L_AXIS: str = "LSTAR"
    LSTAR_FIELD: str = "EXTERNAL"           # "IGRF" or "EXTERNAL" (as in global_field_map)
    EXTERNAL_MODEL: str = "T05"
    # How L*/Lm are computed for PROBA-V:
    #   "EQUATORIAL" trace the field line through the spacecraft to the magnetic
    #                equator and compute L* there for particles with equatorial
    #                pitch angle LSTAR_ALPHA_DEG.  Valid on (almost) every closed
    #                field line -> dense L* along the LEO orbit.
    #   "LOCAL"      compute L* at the spacecraft with LOCAL pitch angle
    #                LSTAR_ALPHA_DEG.  At LEO most points are in the drift loss
    #                cone and L* is NaN (sparse).
    LSTAR_METHOD: str = "EQUATORIAL"
    # Pitch angle given to IRBEM (equatorial for "EQUATORIAL", local for "LOCAL").
    # 90 deg = particles mirroring at the equator / at the spacecraft.
    LSTAR_ALPHA_DEG: float = 90.0
    CHUNK: int = 240                        # points per IRBEM call (= cache unit)
    QD_DIR: str = "QinDenton"
    CACHE_DIR: str = ".map_cache"

    # ---- plot ---------------------------------------------------------------
    PLOT_MODE: str = "SCATTER"              # "SCATTER" (each binned sample) or "GRID"
    SCATTER_S: float = 20.0                 # marker size, PROBA-V panels
    SCATTER_S_RBSP: float = 15.0            # marker size, Van Allen panels
    TIME_BIN_H: float = 0.5                 # GRID: hours per column
    L_MIN: float = 1.0
    L_MAX: float = 6.0
    L_BIN: float = 0.1                      # GRID: L bin
    L_CONTAM_LINE: Optional[float] = 2.0    # dashed line: proton contamination below (None = off)
    CMAP: str = "jet"
    VMIN: Optional[float] = None            # None = 1st percentile of each panel
    VMAX: Optional[float] = None            # None = 99.5th percentile of each panel
    PANEL_H: float = 3.0                    # height (inches) of each flux panel
    SYMH_H: float = 1.8                     # height (inches) of the SYM-H panel
    OUTPUT_DIR: str = "figures"
    OUTPUT: str = ""                        # empty = automatic name
    SAVE_CSV: bool = True                   # also save the DataFrames
    DIAG: bool = True                       # also save the validity map (lon x lat)
    DPI: int = 200
    SHOW: bool = True


def ch_name(label):
    """'500-600 keV' -> 'flux_500_600keV' (DataFrame column name)."""
    return "flux_" + label.replace(" ", "").replace("-", "_")


def method_key(cfg):
    """Validated, upper-case LSTAR_METHOD."""
    key = str(cfg.LSTAR_METHOD).strip().upper()
    if key not in ("EQUATORIAL", "LOCAL"):
        raise ValueError(f"LSTAR_METHOD must be 'EQUATORIAL' or 'LOCAL' (got {cfg.LSTAR_METHOD!r}).")
    return key


def axis_info(cfg, field_label):
    """(DataFrame column, y-axis label, tag for the title) of cfg.L_AXIS (PROBA-V)."""
    key = str(cfg.L_AXIS).strip().upper()
    alpha_txt = (f"alpha_eq={cfg.LSTAR_ALPHA_DEG:g} deg" if method_key(cfg) == "EQUATORIAL"
                 else f"alpha_local={cfg.LSTAR_ALPHA_DEG:g} deg")
    if key == "LM":
        return "L_m", "L (McIlwain)", f"L: McIlwain, {field_label}, {alpha_txt}"
    if key == "LSTAR":
        return "L_star", "L*", f"L*: {field_label}, {alpha_txt}"
    if key == "LI":
        return "L_file", "L (EPT file, LI)", "L: column LI of the EPT file"
    raise ValueError(f"L_AXIS must be 'LSTAR', 'LM' or 'LI' (got {cfg.L_AXIS!r}).")


def rbsp_label(inst, energy_kev):
    """('MAGEIS', 500.0) -> 'MagEIS 500 keV' (panel label and dict key)."""
    name = "HOPE" if str(inst).upper() == "HOPE" else "MagEIS"
    return f"{name} {energy_kev:g} keV"


#%%
# =============================================================================
# SECTION 2 - FIND AND READ PROBA-V/EPT L1d FILES (local)
# =============================================================================
def get_day_file(cfg, day):
    """
    Path of the L1d file of `day` (gz or plain text), or None (day skipped).
    Looks in PROBAV_DIR, then in the Google Drive folder; if it is in neither, it
    is downloaded from the ESA portal (see probav_download.py).
    """
    base = Path(cfg.PROBAV_DIR).expanduser()
    name = f"PROBAV_EPT_{day:%Y%m%d}_L1d.dat"
    for folder in (base / f"{day:%Y%m}", base):
        for cand in (folder / (name + ".gz"), folder / name):
            if cand.exists() and cand.stat().st_size > 0:
                return cand
    return get_file(day)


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
# SECTION 3 - CLEAN AND BIN  ->  DataFrame  (PROBA-V)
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
# SECTION 4 - L* AND Lm ALONG THE PROBA-V ORBIT
# =============================================================================
def magnetic_equator_coords(irb, spc, ticks, loci, ext, omnivals, n):
    """
    Trace the field line through each spacecraft position to the magnetic
    equator (IRBEM find_magequator) and return
        (Coords of the equatorial points [GEO, cartesian, Re], bad[n] bool).
    `bad` marks points where IRBEM returned no equator (open field line, fill
    value -1e31, point inside the Earth...).  Those rows hold a harmless dummy
    position so that the following get_Lstar call can still run for the chunk;
    the caller sets their results to NaN.
    """
    eq = irb.find_magequator(ticks, loci, extMag=ext, omnivals=omnivals)
    # spacepy returns {'Bmin': array(n), 'loci': Coords (GEO, cartesian, Re)};
    # bad points are already NaN.  Older/other versions may use another key.
    key = next((k for k in ("loci", "XGEO", "xGEO", "GEO") if k in eq), None)
    if key is None:
        raise KeyError(f"find_magequator: no equator-position key in output; keys = {list(eq.keys())}")
    pos = eq[key]
    x = np.asarray(getattr(pos, "data", pos), dtype=float)   # Coords -> ndarray
    if x.ndim == 1:
        x = x.reshape(-1, 3)
    if x.shape != (n, 3) and x.shape == (3, n):
        x = x.T
    if x.shape != (n, 3):
        raise ValueError(f"find_magequator['{key}'] has shape {x.shape}, expected ({n}, 3).")
    bad = (~np.isfinite(x).all(axis=1)
           | (np.abs(x) > 1e10).any(axis=1)             # IRBEM fill = -1e31
           | (np.linalg.norm(np.nan_to_num(x), axis=1) < 1.0))
    x = np.where(bad[:, None], np.array([[4.0, 0.0, 0.0]]), x)
    coords = spc.Coords(x, "GEO", "car", units=["Re", "Re", "Re"], ticks=ticks)
    return coords, bad


def add_lstar(df, cfg, mcfg):
    """
    Add the columns 'L_star' and 'L_m' to `df`.  IRBEM get_Lstar is called in
    chunks of cfg.CHUNK points, each chunk cached on disk (an interrupted run
    resumes).  Same field as Layer B of global_field_map.py:
        LSTAR_FIELD = 'IGRF'     -> extMag '0'
        LSTAR_FIELD = 'EXTERNAL' -> IGRF + EXTERNAL_MODEL (Qin-Denton drivers)

    LSTAR_METHOD = 'EQUATORIAL' (default)
        1. find_magequator: point where the field line through the spacecraft
           crosses the magnetic equator (minimum |B| along the line);
        2. get_Lstar at that point with alpha = LSTAR_ALPHA_DEG (equatorial
           pitch angle, 90 = equatorially mirroring particles).
        L* is NaN only where the field line is open / the drift shell does not
        close.
    LSTAR_METHOD = 'LOCAL'
        get_Lstar at the spacecraft with the LOCAL pitch angle LSTAR_ALPHA_DEG.
        At LEO most points are in the drift loss cone -> L* NaN (sparse).

    L_m: McIlwain L returned by the same call (same reference point).
    """
    method = method_key(cfg)
    alpha = float(cfg.LSTAR_ALPHA_DEG)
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
    print(f"Computing L*/Lm ({lstar_field_label(mcfg)}, method = {method}, "
          f"alpha = {alpha:g} deg) for {n} points in {n_chunks} chunks of {cfg.CHUNK}...")

    for k, i0 in enumerate(range(0, n, cfg.CHUNK)):
        sl = slice(i0, min(n, i0 + cfg.CHUNK))
        m = sl.stop - sl.start
        # kind changed to *_v3: v1/v2 caches hold L* at the spacecraft only
        key = dict(kind="probav_lstar_v3", method=method, t0=t[sl][0].isoformat(), n=int(m),
                   ext=str(ext), alpha=alpha,
                   h=hashlib.sha1(np.round(xyz[sl], 4).tobytes()).hexdigest())

        def _calc(sl=sl, m=m):
            ticks = spt.Ticktock(list(t[sl]), "UTC")
            loci = spc.Coords(xyz[sl], "GEO", "sph", units=["Re", "deg", "deg"], ticks=ticks)
            omnivals = get_omnivals(mcfg, ticks, ext)
            bad = np.zeros(m, dtype=bool)
            if method == "EQUATORIAL":
                loci_use, bad = magnetic_equator_coords(irb, spc, ticks, loci, ext, omnivals, m)
            else:
                loci_use = loci
            out = irb.get_Lstar(ticks, loci_use, alpha=[alpha],
                                extMag=ext, omnivals=omnivals)
            cols = []
            for name in ("Lstar", "Lm"):
                if name in out:
                    v = np.asarray(out[name], dtype=float)
                    if v.ndim > 1:
                        v = v[:, 0]
                else:
                    warnings.warn(f"IRBEM output has no '{name}' key; keys = {list(out.keys())}")
                    v = np.full(m, np.nan)
                v = v.copy()
                v[(v <= 0) | (v > 50) | ~np.isfinite(v)] = np.nan   # IRBEM fill = -1e31
                v[bad] = np.nan                                      # no magnetic equator found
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
    if n_s == 0 and str(cfg.L_AXIS).upper() == "LSTAR":
        warnings.warn("L* is NaN everywhere (see the warnings above for the IRBEM error): "
                      "try --lstar-field IGRF, or --l-axis LI (L from the EPT file).")
    return out


#%%
# =============================================================================
# SECTION 5 - DOWNLOAD HELPERS AND CDF READER (Van Allen Probes, OMNI)
# =============================================================================
_UA = {"User-Agent": "Mozilla/5.0 (proba_v_lstar_time.py)"}
_LISTING_CACHE = {}


def http_get_text(url, timeout=60):
    """Text of an HTTP(S) page (directory listing)."""
    import urllib.request          # local import: works even if the imports cell was not re-run
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def http_download(url, dest, timeout=120):
    """Stream `url` into `dest` (via a .part file, renamed when complete)."""
    import urllib.request          # local import: works even if the imports cell was not re-run
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers=_UA)
    t0 = time.time()
    done = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
        while True:
            blk = resp.read(1 << 20)
            if not blk:
                break
            fh.write(blk)
            done += len(blk)
    tmp.replace(dest)
    print(f"    downloaded {dest.name}  ({done / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
    return dest


def remote_listing(dir_url):
    """Names of the .cdf links in an Apache-style directory listing (cached)."""
    import re
    if dir_url not in _LISTING_CACHE:
        html = http_get_text(dir_url)
        _LISTING_CACHE[dir_url] = re.findall(r'href="([^"?#]*\.cdf)"', html)
    return _LISTING_CACHE[dir_url]


def version_key(name):
    """'..._v7.1.0.cdf' -> (7, 1, 0), so that the highest version sorts last."""
    import re
    m = re.search(r"_v(\d+(?:\.\d+)*)\.cdf$", str(name))
    return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)


def pick_remote(dir_url, pattern):
    """Highest-version file name in `dir_url` matching the regex `pattern`, or None."""
    import re
    names = [n.split("/")[-1] for n in remote_listing(dir_url) if re.search(pattern, n)]
    return max(names, key=version_key) if names else None


def pick_local(base, glob):
    """Highest-version non-empty file matching `glob` under `base` (recursive), or None."""
    base = Path(base).expanduser()
    if not base.exists():
        return None
    cands = [p for p in base.rglob(glob) if p.is_file() and p.stat().st_size > 0]
    return max(cands, key=lambda p: version_key(p.name)) if cands else None


class CdfFile:
    """
    Minimal CDF reader: cdflib if installed, otherwise spacepy.pycdf (this needs
    the NASA CDF library).  Methods: names(), var(name) -> ndarray,
    time(name) -> DatetimeIndex.  Use as a context manager.
    """

    def __init__(self, path):
        self.path = str(path)
        self._names = None
        try:
            import cdflib
            self._kind, self._lib = "cdflib", cdflib
            self._cdf = cdflib.CDF(self.path)
        except ImportError:
            try:
                from spacepy import pycdf
                self._kind, self._lib = "pycdf", pycdf
                self._cdf = pycdf.CDF(self.path)
            except Exception as err:
                raise ImportError("Reading CDF files needs cdflib (pip install cdflib) or "
                                  f"spacepy.pycdf with the NASA CDF library ({err}).")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            if self._kind == "pycdf":
                self._cdf.close()
            elif hasattr(self._cdf, "close"):
                self._cdf.close()
        except Exception:
            pass
        return False

    def names(self):
        if self._names is None:
            if self._kind == "cdflib":
                info = self._cdf.cdf_info()
                get = info.get if isinstance(info, dict) else (lambda k, d=None: getattr(info, k, d))
                self._names = list(get("rVariables") or []) + list(get("zVariables") or [])
            else:
                self._names = list(self._cdf.keys())
        return self._names

    def var(self, name):
        if self._kind == "cdflib":
            return np.asarray(self._cdf.varget(name))
        return np.asarray(self._cdf[name][...])

    def time(self, name):
        if self._kind == "cdflib":
            ep = self._cdf.varget(name)
            return pd.DatetimeIndex(pd.to_datetime(self._lib.cdfepoch.to_datetime(ep)))
        return pd.DatetimeIndex(pd.to_datetime(list(self._cdf[name][...])))


#%%
# =============================================================================
# SECTION 6 - VAN ALLEN PROBES (RBSP-ECT L3: HOPE and MagEIS)
# =============================================================================
# CDF layout (SPASE / CDAWeb metadata):
#   MagEIS L3 sectors : Epoch, FEDU[t, 25 E, 11 alpha] (+ FEDU_CORR), FEDU_Energy [keV],
#                       FEDU_Alpha [deg], L_star (for a 90 deg particle, IGRF + OP77Q)
#   HOPE   L3 pitch   : Epoch_Ele, FEDU[t, 72 E, 11 alpha], HOPE_ENERGY_Ele [eV],
#                       PITCH_ANGLE [deg], L_star_Ele (IGRF + OP77Q)
# The axis order of FEDU is detected from the array sizes, not assumed.
RBSP_INST = {
    "MAGEIS": dict(subdir="mageis/sectors/rel04", epoch="Epoch", flux=None,
                   energy="FEDU_Energy", escale=1.0, alpha="FEDU_Alpha",
                   lstar=("L_star", "Lstar")),
    "HOPE": dict(subdir="hope/pitchangle/rel04", epoch="Epoch_Ele", flux=("FEDU",),
                 energy="HOPE_ENERGY_Ele", escale=1.0e-3, alpha="PITCH_ANGLE",
                 lstar=("L_star_Ele", "L_star")),
}
RBSP_BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/rbsp"


def get_rbsp_file(cfg, probe, inst, day):
    """Local CDF path of (probe, instrument, day); downloads it when missing."""
    spec = RBSP_INST[inst]
    date = f"{day:%Y%m%d}"
    base = Path(cfg.RBSP_DIR).expanduser() / f"rbsp{probe}" / inst.lower()
    path = pick_local(base, f"*_{date}_v*.cdf")
    if path is not None:
        return path
    if not cfg.DOWNLOAD:
        warnings.warn(f"RBSP-{probe.upper()} {inst} {day:%Y-%m-%d}: no local file in '{base}' "
                      "and DOWNLOAD is off: skipped.")
        return None
    dir_url = f"{RBSP_BASE_URL}/rbsp{probe}/l3/ect/{spec['subdir']}/{day:%Y}/"
    try:
        name = pick_remote(dir_url, rf"_{date}_v[\d.]+\.cdf$")
        if name is None:
            warnings.warn(f"RBSP-{probe.upper()} {inst} {day:%Y-%m-%d}: no file for this day in {dir_url}")
            return None
        return http_download(dir_url + name, base / f"{day:%Y}" / name)
    except Exception as err:
        warnings.warn(f"RBSP-{probe.upper()} {inst} {day:%Y-%m-%d}: download from {dir_url} failed "
                      f"({type(err).__name__}: {err}).")
        return None


def one_d(a):
    """Energy / pitch-angle table -> 1-D (median over time if it is stored per record)."""
    a = np.asarray(a, dtype=float)
    a = np.where(np.isfinite(a) & (a > -1e20), a, np.nan)
    if a.ndim >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(a.reshape(a.shape[0], -1), axis=0)
    return a.ravel()


def to_tea(F, nt, ne, na):
    """Reorder a flux array to [time, energy, alpha] using the known sizes."""
    F = np.asarray(F, dtype=float)
    if F.ndim != 3 or F.shape[0] != nt:
        raise ValueError(f"flux array has shape {F.shape}; expected time axis of length {nt} first.")
    s1, s2 = F.shape[1:]
    if (s1, s2) == (ne, na):
        return F
    if (s1, s2) == (na, ne):
        return np.swapaxes(F, 1, 2)
    raise ValueError(f"flux array shape {F.shape} does not match {nt} times, {ne} energies, {na} pitch angles.")


def read_rbsp_file(path, inst, probe, cfg):
    """
    Read one ECT L3 file.  Returns {panel label: DataFrame} for every requested
    channel of `inst`, binned in time (cfg.RBSP_BIN_S), with columns
    L_star, flux [1/(s cm2 sr MeV)], probe, E_keV (centroid actually used).
    """
    spec = RBSP_INST[inst]
    targets = [e for i, e in cfg.RBSP_CHANNELS if str(i).upper() == inst]
    flux_names = tuple(cfg.MAGEIS_FLUX_VARS) if spec["flux"] is None else spec["flux"]
    out = {}
    with CdfFile(path) as f:
        names = f.names()
        fname = next((n for n in flux_names if n in names), None)
        lname = next((n for n in spec["lstar"] if n in names), None)
        for need, what in ((fname, f"flux variable (one of {flux_names})"),
                           (lname, f"L* variable (one of {spec['lstar']})"),
                           (spec["epoch"] if spec["epoch"] in names else None, f"'{spec['epoch']}'"),
                           (spec["energy"] if spec["energy"] in names else None, f"'{spec['energy']}'"),
                           (spec["alpha"] if spec["alpha"] in names else None, f"'{spec['alpha']}'")):
            if need is None:
                raise KeyError(f"{Path(path).name}: missing {what}.  Variables in the file: {names}")
        t = f.time(spec["epoch"])
        E = one_d(f.var(spec["energy"])) * spec["escale"]           # keV
        A = one_d(f.var(spec["alpha"]))                              # deg
        F = to_tea(f.var(fname), len(t), len(E), len(A))
        Ls = np.asarray(f.var(lname), dtype=float)
    if Ls.ndim > 1:
        warnings.warn(f"{Path(path).name}: '{lname}' has shape {Ls.shape}; using its first column.")
        Ls = Ls.reshape(Ls.shape[0], -1)[:, 0]
    if len(Ls) != len(t):
        raise ValueError(f"{Path(path).name}: '{lname}' has {len(Ls)} values but the time axis has {len(t)}.")
    Ls = np.where(np.isfinite(Ls) & (Ls > 0) & (Ls < 50), Ls, np.nan)

    # pitch-angle bins to average (default 90 +/- 20 deg)
    okA = np.isfinite(A) & (A >= 0) & (A <= 180)
    sel = okA & (np.abs(A - cfg.RBSP_PA_CENTER) <= cfg.RBSP_PA_HALF)
    if not sel.any():
        sel = np.zeros(len(A), dtype=bool)
        sel[int(np.argmin(np.where(okA, np.abs(A - cfg.RBSP_PA_CENTER), np.inf)))] = True
    pa_used = A[sel]

    inside = (t >= cfg.START) & (t < cfg.END)
    Efinite = np.where(np.isfinite(E), E, np.inf)
    for e_t in targets:
        ie = int(np.argmin(np.abs(Efinite - e_t)))
        e_c = float(E[ie])
        label = rbsp_label(inst, e_t)
        if not np.isfinite(e_c) or abs(e_c - e_t) / e_t > cfg.RBSP_E_TOL:
            warnings.warn(f"{label}, RBSP-{probe.upper()}: nearest channel is {e_c:.4g} keV "
                          f"(> {100 * cfg.RBSP_E_TOL:.0f}% from {e_t:g} keV): skipped.")
            continue
        sub = F[:, ie, :][:, sel]
        valid = np.isfinite(sub) & (sub > 0) & (sub < 1e20)          # fill = -1e31
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f1 = np.nanmean(np.where(valid, sub, np.nan), axis=1) * 1.0e3   # /keV -> /MeV
        d = pd.DataFrame({"time": t, "L_star": Ls, "flux": f1})[inside]
        d = d.dropna(subset=["L_star", "flux"])
        if d.empty:
            continue
        g = d.groupby(d["time"].dt.floor(f"{int(cfg.RBSP_BIN_S)}s"))
        b = pd.DataFrame({"L_star": g["L_star"].median(), "flux": g["flux"].median()})
        b.index = b.index + pd.Timedelta(seconds=cfg.RBSP_BIN_S / 2.0)
        b.index.name = "time"
        b["probe"] = probe.upper()
        b["E_keV"] = e_c
        out[label] = b
        if not hasattr(read_rbsp_file, "_seen"):
            read_rbsp_file._seen = set()
        tag = (label, probe)
        if tag not in read_rbsp_file._seen:                          # print once per run
            read_rbsp_file._seen.add(tag)
            print(f"  {label} RBSP-{probe.upper()}: channel #{ie} centroid {e_c:.4g} keV, "
                  f"flux var '{fname}', pitch bins (deg) {np.round(pa_used, 1).tolist()}, "
                  f"L* var '{lname}'")
    return out


def load_rbsp(cfg):
    """
    Download (if needed), read and bin all Van Allen Probes channels for
    [START, END).  Returns {panel label: DataFrame} in the order of cfg.RBSP_CHANNELS.
    """
    insts = sorted({str(i).upper() for i, _ in cfg.RBSP_CHANNELS})
    for i in insts:
        if i not in RBSP_INST:
            raise ValueError(f"Unknown RBSP instrument {i!r}; use 'HOPE' or 'MAGEIS'.")
    labels = [rbsp_label(i, e) for i, e in cfg.RBSP_CHANNELS]
    parts = {lab: [] for lab in labels}
    day = datetime(cfg.START.year, cfg.START.month, cfg.START.day)
    last = cfg.END - timedelta(seconds=1)
    last = datetime(last.year, last.month, last.day)
    print(f"Van Allen Probes {[p.upper() for p in cfg.RBSP_PROBES]} | "
          f"{', '.join(insts)} | files in {cfg.RBSP_DIR}")
    while day <= last:
        for probe in cfg.RBSP_PROBES:
            for inst in insts:
                path = get_rbsp_file(cfg, probe, inst, day)
                if path is None:
                    continue
                try:
                    res = read_rbsp_file(path, inst, probe, cfg)
                except Exception as err:
                    warnings.warn(f"RBSP-{probe.upper()} {inst} {day:%Y-%m-%d}: could not read "
                                  f"'{path}' ({type(err).__name__}: {err})")
                    continue
                for lab, d in res.items():
                    parts[lab].append(d)
        day += timedelta(days=1)
    out = {}
    for lab in labels:
        if parts[lab]:
            out[lab] = pd.concat(parts[lab]).sort_index()
            n_by_probe = out[lab]["probe"].value_counts().to_dict()
            print(f"  {lab}: {len(out[lab])} bins of {cfg.RBSP_BIN_S} s  {n_by_probe}")
        else:
            warnings.warn(f"{lab}: no Van Allen data for this period.")
    return out


#%%
# =============================================================================
# SECTION 7 - SYM-H (OMNI HRO 1 min, CDAWeb)
# =============================================================================
OMNI_URL = "https://cdaweb.gsfc.nasa.gov/istp_public/data/omni/hro_1min"


def get_omni_file(cfg, year, month):
    """Local path of the OMNI HRO 1-min monthly CDF; downloads it when missing."""
    stem = f"omni_hro_1min_{year}{month:02d}01"
    path = pick_local(cfg.OMNI_DIR, f"{stem}_v*.cdf")
    if path is not None:
        return path
    if not cfg.DOWNLOAD:
        warnings.warn(f"OMNI {year}-{month:02d}: no local file in '{cfg.OMNI_DIR}' and DOWNLOAD is off.")
        return None
    dir_url = f"{OMNI_URL}/{year}/"
    try:
        try:
            name = pick_remote(dir_url, rf"{stem}_v[\d.]+\.cdf$") or f"{stem}_v01.cdf"
        except Exception:
            name = f"{stem}_v01.cdf"                 # listing not available: try the usual name
        return http_download(dir_url + name, Path(cfg.OMNI_DIR).expanduser() / name)
    except Exception as err:
        warnings.warn(f"OMNI {year}-{month:02d}: download from {dir_url} failed "
                      f"({type(err).__name__}: {err}).")
        return None


def load_symh(cfg):
    """SYM-H [nT] as a pandas Series (index = UTC time) for [START, END); NaN = gap."""
    months = []
    cur = datetime(cfg.START.year, cfg.START.month, 1)
    last = cfg.END - timedelta(seconds=1)
    while cur <= last:
        months.append((cur.year, cur.month))
        cur = datetime(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
    print(f"SYM-H (OMNI HRO 1 min) | months {['%d-%02d' % ym for ym in months]} | files in {cfg.OMNI_DIR}")
    parts = []
    for y, m in months:
        path = get_omni_file(cfg, y, m)
        if path is None:
            continue
        try:
            with CdfFile(path) as f:
                names = f.names()
                low = {n.lower().replace("-", "_"): n for n in names}
                vname = low.get("sym_h") or low.get("symh")
                ename = "Epoch" if "Epoch" in names else next((n for n in names if n.lower() == "epoch"), None)
                if vname is None or ename is None:
                    raise KeyError(f"no SYM_H / Epoch variable in {Path(path).name}; variables: {names}")
                tt = f.time(ename)
                v = np.asarray(f.var(vname), dtype=float).ravel()
            v = np.where(np.isfinite(v) & (np.abs(v) < 9999.0), v, np.nan)   # OMNI fill = 99999
            parts.append(pd.Series(v, index=tt, name="SYM_H"))
        except Exception as err:
            warnings.warn(f"OMNI {y}-{m:02d}: could not read '{path}' ({type(err).__name__}: {err})")
    if not parts:
        warnings.warn("No SYM-H data could be read: the SYM-H panel is omitted.")
        return None
    s = pd.concat(parts).sort_index()
    s = s[(s.index >= cfg.START) & (s.index < cfg.END)]
    s.index.name = "time"
    print(f"  SYM-H: {int(s.notna().sum())} valid minutes, min = {s.min():.0f} nT, "
          f"max = {s.max():.0f} nT")
    return s


#%%
# =============================================================================
# SECTION 8 - PLOT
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


def build_panels(df, rbsp, cfg, field_label):
    """
    List of flux panels, top to bottom: Van Allen Probes (config order), then PROBA-V.
    Each panel is a dict: title, data (DataFrame indexed by time), ycol, fcol, ylabel,
    contam (draw the proton-contamination line), size (scatter marker size).
    """
    panels = []
    for inst, e_t in cfg.RBSP_CHANNELS:
        lab = rbsp_label(inst, e_t)
        d = (rbsp or {}).get(lab)
        if d is None:
            continue
        cent = d.groupby("probe")["E_keV"].median()
        cent_txt = ", ".join(f"{p}: {v:.3g}" for p, v in cent.items())
        panels.append(dict(title=f"Van Allen Probes  {lab}   (centroid {cent_txt} keV)",
                           data=d, ycol="L_star", fcol="flux", ylabel="L*", contam=False,
                           size=cfg.SCATTER_S_RBSP, n_unit=f"{cfg.RBSP_BIN_S} s"))
    ycol, ylabel, _tag = axis_info(cfg, field_label)
    for label, _col in cfg.CHANNELS:
        panels.append(dict(title=f"PROBA-V/EPT  {label}", data=df, ycol=ycol, fcol=ch_name(label),
                           ylabel=ylabel, contam=True, size=cfg.SCATTER_S, n_unit=f"{cfg.BIN_S} s"))
    return panels


def plot_stack(df, rbsp, symh, cfg, field_label, title):
    """
    One figure: [SYM-H] + one flux panel per channel, shared time axis.
    x = time, y = L* (L axis of PROBA-V as chosen in cfg.L_AXIS), color = flux (log).
    """
    _ycol, _ylabel, tag = axis_info(cfg, field_label)
    mode = str(cfg.PLOT_MODE).strip().upper()
    if mode not in ("SCATTER", "GRID"):
        raise ValueError(f"PLOT_MODE must be 'SCATTER' or 'GRID' (got {cfg.PLOT_MODE!r}).")
    panels = build_panels(df, rbsp, cfg, field_label)
    has_sym = symh is not None and len(symh) > 0
    nrows = len(panels) + int(has_sym)
    ratios = ([cfg.SYMH_H / cfg.PANEL_H] if has_sym else []) + [1.0] * len(panels)
    height = cfg.PANEL_H * len(panels) + (cfg.SYMH_H if has_sym else 0.0) + 0.8

    fig = plt.figure(figsize=(13, height), constrained_layout=True)
    gs = fig.add_gridspec(nrows, 2, width_ratios=[1.0, 0.015], height_ratios=ratios)
    axes, caxes = [], []
    for i in range(nrows):
        axes.append(fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None))
        caxes.append(fig.add_subplot(gs[i, 1]))
    cmap = plt.get_cmap(cfg.CMAP).copy()
    cmap.set_bad("0.88")
    x0, x1 = mdates.date2num(cfg.START), mdates.date2num(cfg.END)

    k = 0
    if has_sym:
        ax, cax = axes[0], caxes[0]
        cax.axis("off")
        ax.plot(mdates.date2num(symh.index.to_pydatetime()), symh.to_numpy(float),
                color="k", lw=0.8)
        ax.axhline(0.0, color="0.5", lw=0.6)
        ax.set_ylabel("SYM-H [nT]")
        ax.set_title("OMNI  SYM-H  (1 min)", loc="left", fontsize=11)
        ax.grid(alpha=0.25, lw=0.4)
        k = 1

    for ax, cax, p in zip(axes[k:], caxes[k:], panels):
        d = p["data"][[p["ycol"], p["fcol"]]].dropna()
        d = d[(d[p["ycol"]] >= cfg.L_MIN) & (d[p["ycol"]] <= cfg.L_MAX)]
        ax.set_facecolor("0.93" if mode == "SCATTER" else "0.88")
        if d.empty:
            warnings.warn(f"{p['title']}: no valid ({p['ycol']}, flux) point to plot.")
            ax.set_title(f"{p['title']}  (no data)", loc="left", fontsize=11)
            cax.axis("off")
            ax.set_ylim(cfg.L_MIN, cfg.L_MAX)
            ax.set_ylabel(p["ylabel"])
            continue
        fin = d[p["fcol"]].to_numpy(float)
        vmin = cfg.VMIN if cfg.VMIN is not None else np.nanpercentile(fin, 1)
        vmax = cfg.VMAX if cfg.VMAX is not None else np.nanpercentile(fin, 99.5)
        if not vmax > vmin:
            vmin, vmax = fin.min() / 2, fin.max() * 2
        norm = LogNorm(vmin=vmin, vmax=vmax)

        if mode == "SCATTER":
            x = mdates.date2num(d.index.to_pydatetime())
            pc = ax.scatter(x, d[p["ycol"]].to_numpy(float), c=fin, s=p["size"], cmap=cmap,
                            norm=norm, linewidths=0, rasterized=True)
        else:
            edges_t, edges_L, Z = grid_L_time(p["data"], p["fcol"], p["ycol"], cfg)
            pc = ax.pcolormesh(mdates.date2num(edges_t), edges_L, np.ma.masked_invalid(Z),
                               cmap=cmap, norm=norm, shading="flat")
        cb = fig.colorbar(pc, cax=cax)
        cb.set_label("Electron flux  [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$]", fontsize=9)
        if p["contam"] and cfg.L_CONTAM_LINE is not None and cfg.L_MIN < cfg.L_CONTAM_LINE < cfg.L_MAX:
            ax.axhline(cfg.L_CONTAM_LINE, color="k", ls="--", lw=0.8)
            ax.text(0.995, (cfg.L_CONTAM_LINE - cfg.L_MIN) / (cfg.L_MAX - cfg.L_MIN) - 0.02,
                    "below: likely proton contamination", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8)
        ax.set_ylim(cfg.L_MIN, cfg.L_MAX)
        ax.set_ylabel(p["ylabel"])
        ax.set_title(f"{p['title']}   (N = {len(d)} bins of {p['n_unit']})", loc="left", fontsize=11)
        ax.grid(alpha=0.25, lw=0.4)

    axes[0].set_xlim(x0, x1)
    loc = mdates.AutoDateLocator()
    axes[-1].xaxis_date()
    axes[-1].xaxis.set_major_locator(loc)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    axes[-1].set_xlabel("UTC")
    for ax in axes[:-1]:
        ax.label_outer()
    extra = (f"{cfg.TIME_BIN_H:g} h x {cfg.L_BIN:g} L bins" if mode == "GRID"
             else "binned samples")
    sub = f"PROBA-V  {tag}"
    if rbsp:
        sub += (f"   |   Van Allen Probes {'+'.join(p.upper() for p in cfg.RBSP_PROBES)}: "
                f"L* from the ECT files (IGRF+OP77Q, 90 deg), flux at "
                f"{cfg.RBSP_PA_CENTER:g}+/-{cfg.RBSP_PA_HALF:g} deg")
    fig.suptitle(f"{title}   |   {extra}\n{sub}", fontsize=11)
    return fig


def plot_validity(df, cfg, field_label):
    """Diagnostic: where (lon x lat) are L* and Lm valid or NaN (PROBA-V)."""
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
    fig.suptitle(f"{field_label}, {method_key(cfg)}, alpha = {cfg.LSTAR_ALPHA_DEG:g} deg   |   "
                 f"{cfg.START:%Y-%m-%d} to {cfg.END:%Y-%m-%d}", fontsize=12)
    return fig


#%%
# =============================================================================
# SECTION 9 - MAIN
# =============================================================================
def parse_args(cfg):
    p = argparse.ArgumentParser(description="PROBA-V/EPT + Van Allen Probes electron flux in L*-time, with SYM-H")
    p.add_argument("--start", help="UTC, e.g. 2015-06-22 or 2015-06-22T06:00")
    p.add_argument("--end", help="UTC (exclusive)")
    p.add_argument("--data-dir", help="folder with the EPT L1d files (PROBAV_DIR)")
    p.add_argument("--rbsp-dir", help="folder for the Van Allen Probes CDF files (RBSP_DIR)")
    p.add_argument("--omni-dir", help="folder for the OMNI CDF files (OMNI_DIR)")
    p.add_argument("--no-rbsp", action="store_true", help="do not plot the Van Allen Probes")
    p.add_argument("--no-symh", action="store_true", help="do not plot SYM-H")
    p.add_argument("--no-download", action="store_true", help="never download: use local files only")
    p.add_argument("--l-axis", help="PROBA-V y axis: LSTAR (default), LM (McIlwain L) or LI (EPT file)")
    p.add_argument("--lstar-method", help="EQUATORIAL (default, dense L*) or LOCAL (L* at the "
                                          "spacecraft, sparse at LEO)")
    p.add_argument("--plot-mode", help="SCATTER or GRID")
    p.add_argument("--chi2-max", type=float, help="discard samples with e-Chi2 >= this value")
    p.add_argument("--lstar-field", help="IGRF or EXTERNAL")
    p.add_argument("--model", help="external field model (T89, T96, T01, T01STORM, T05)")
    p.add_argument("--bin-s", type=int, help="time bin of the PROBA-V DataFrame, seconds")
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
    if a.rbsp_dir:
        cfg = replace(cfg, RBSP_DIR=a.rbsp_dir)
    if a.omni_dir:
        cfg = replace(cfg, OMNI_DIR=a.omni_dir)
    if a.no_rbsp:
        cfg = replace(cfg, RBSP_ON=False)
    if a.no_symh:
        cfg = replace(cfg, SYMH_ON=False)
    if a.no_download:
        cfg = replace(cfg, DOWNLOAD=False)
    if a.l_axis:
        cfg = replace(cfg, L_AXIS=a.l_axis.strip().upper())
    if a.lstar_method:
        cfg = replace(cfg, LSTAR_METHOD=a.lstar_method.strip().upper())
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
    method_key(cfg)                         # validates LSTAR_METHOD before any work
    axis_info(cfg, field_label)             # validates L_AXIS before any work
    if cfg.RBSP_ON and str(cfg.L_AXIS).upper() != "LSTAR":
        warnings.warn("L_AXIS is not LSTAR: the PROBA-V panels use "
                      f"{cfg.L_AXIS} but the Van Allen panels always use L*.")

    print(f"PROBA-V/EPT | {cfg.START:%Y-%m-%d %H:%M} -> {cfg.END:%Y-%m-%d %H:%M} UTC")
    raw = load_proba_v(cfg)
    df = bin_proba_v(raw, cfg)
    df = add_lstar(df, cfg, mcfg)

    rbsp = load_rbsp(cfg) if cfg.RBSP_ON else {}
    symh = load_symh(cfg) if cfg.SYMH_ON else None

    out_dir = Path(cfg.OUTPUT_DIR).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"probav_ept_{cfg.L_AXIS.lower()}_{cfg.START:%Y%m%d}_{cfg.END:%Y%m%d}"
    if cfg.SAVE_CSV:
        csv_path = out_dir / f"{stem}.csv"
        df.to_csv(csv_path)
        print(f"DataFrame saved: {csv_path.resolve()}")
        if rbsp:
            long = pd.concat([d.assign(channel=lab) for lab, d in rbsp.items()])
            long = long.rename(columns={"flux": "flux_per_MeV"})
            rpath = out_dir / f"rbsp_{cfg.START:%Y%m%d}_{cfg.END:%Y%m%d}.csv"
            long.to_csv(rpath)
            print(f"Van Allen DataFrame saved: {rpath.resolve()}")
        if symh is not None:
            spath = out_dir / f"symh_{cfg.START:%Y%m%d}_{cfg.END:%Y%m%d}.csv"
            symh.to_csv(spath)
            print(f"SYM-H saved: {spath.resolve()}")
    print(df.head())

    if cfg.DIAG:
        figd = plot_validity(df, cfg, field_label)
        diag_path = out_dir / f"{stem}_validity.png"
        figd.savefig(diag_path, dpi=cfg.DPI, bbox_inches="tight")
        print(f"Validity map saved: {diag_path.resolve()}")

    fig = plot_stack(df, rbsp, symh, cfg, field_label,
                     f"{cfg.START:%Y-%m-%d} to {cfg.END:%Y-%m-%d}")
    fig_path = out_dir / (cfg.OUTPUT or f"{stem}.png")
    fig.savefig(fig_path, dpi=cfg.DPI, bbox_inches="tight")
    print(f"Figure saved successfully: {fig_path.resolve()}")
    if cfg.SHOW:
        plt.show()
    return df


if __name__ == "__main__":
    main()
