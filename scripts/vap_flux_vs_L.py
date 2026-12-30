#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vap_flux_vs_L.py
================
Electron flux versus L for selected inbound / outbound passes of ONE Van Allen
Probe (RBSP-A or RBSP-B, Config.PROBE), MagEIS (ECT L3), plus SYM-H.

    (a) SYM-H versus time; the selected passes are shaded with the colors of
        their lines in the other panels
    (b) MagEIS  32 keV  flux vs L
    (c) MagEIS 100 keV  flux vs L
    (d) MagEIS 300 keV  flux vs L
    (e) MagEIS 500 keV  flux vs L

Passes
------
For every time in ORBIT_TIMES the orbit that CONTAINS it is taken, from the
apogee before to the apogee after that time (apogee / perigee = max / min of the
geocentric distance in the MagEIS 'Position' variable).  It is split at its
perigee into
    inbound  = apogee  -> perigee
    outbound = perigee -> apogee
and each of them is one line in panels (b)-(e) (PASS_KINDS selects which).  (The default times are all at
perigee, so each line pair is the half orbit before and after that time.)

Flux: FEDU_CORR (or FEDU), averaged over the pitch-angle bins in
PA_CENTER +/- PA_HALF (default 90 +/- 20 deg), in 1/(cm2 s sr MeV).  For each
requested energy the MagEIS channel closest in log(E) is used (printed on run).
L: McIlwain L of the file ('L', 90 deg particles, IGRF + OP77Q); L_VAR = "L_star"
uses Roederer L* instead.

Data are downloaded from SPDF the first time and kept in RBSP_DIR / OMNI_DIR
(same folders as vap_proba_Lshell.py).

Usage
-----
    python vap_flux_vs_L.py
    python vap_flux_vs_L.py --probe a --no-show

Required packages: numpy, pandas, matplotlib, cdflib.  All times are UTC.
"""

#%%
# =============================================================================
# SECTION 0 - IMPORTS
# =============================================================================
import argparse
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


#%%
# =============================================================================
# SECTION 1 - CONFIGURATION  (edit here)
# =============================================================================
# One orbit is plotted for each of these times (UTC): the orbit that contains it.
ORBIT_TIMES = (
    datetime(2015, 6, 21, 9, 35),
    datetime(2015, 6, 22, 12, 50),
    datetime(2015, 6, 23, 6, 35),
    datetime(2015, 6, 24, 9, 50),
    datetime(2015, 6, 25, 13, 5),
)

# MagEIS panels: (requested energy keV, y-axis limits of the flux (None = automatic))
MAGEIS_PANELS = (
    (32.0,  (None, None)),
    (100.0, (None, None)),
    (300.0, (None, None)),
    (500.0, (None, None)),
)

# Colors in pairs per orbit: (orbit 1 inbound, orbit 1 outbound, orbit 2 inbound, ...);
# a pass keeps its color whether or not the other pass of its orbit is plotted.
LINE_COLORS = (
    "#1f4e9c", "#4fb3e8",      # orbit 1: dark blue / light blue
    "#c0392b", "#f39c12",      # orbit 2: red / orange
    "#1e8449", "#9acd32",      # orbit 3: dark green / yellow-green
    "#7d3c98", "#e377c2",      # orbit 4: purple / pink
    "#000000", "#8c8c8c",      # orbit 5: black / grey
    "#8c564b", "#d4a373",      # (spare)
)
PASS_KINDS = ("inbound",)      # passes plotted: ("inbound",), ("outbound",) or both
INBOUND_LS = "-"               # line style of inbound passes
OUTBOUND_LS = "--"             # line style of outbound passes


@dataclass
class Config:
    PROBE: str = "b"                        # "a" or "b"

    # ---- data folders / download --------------------------------------------
    RBSP_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/RBSP_ECT"
    OMNI_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/OMNI"
    DOWNLOAD: bool = True
    HTTP_TIMEOUT: float = 60.0              # s

    # ---- MagEIS -------------------------------------------------------------
    MAGEIS_FLUX_VARS: tuple = ("FEDU_CORR", "FEDU")    # first one present is used
    PA_CENTER: float = 90.0                 # local pitch angle (deg) ...
    PA_HALF: float = 20.0                   # ... +/- this half-width is averaged
    # FEDU_CORR has isolated ~0 values (background-correction artifacts, < 1 while
    # the real flux is > 1e3): values below this floor are discarded.  None = keep all.
    FLUX_FLOOR: Optional[float] = 1.0       # 1/(cm2 s sr MeV)

    # ---- L axis -------------------------------------------------------------
    L_VAR: str = "L"                        # "L" (McIlwain) or "L_star"
    L_RANGE: tuple = (1.5, 6)             # x limits of the flux panels
    L_BIN: float = 0.05                     # median per L bin of each pass (0 = native samples)

    # ---- SYM-H panel --------------------------------------------------------
    SYMH_ON: bool = True
    SYMH_RANGE: Optional[tuple] = None      # (start, end) datetimes; None = whole days around the orbits
    SYMH_LIMITS: tuple = (None, None)       # nT; None = automatic
    SHADE_ALPHA: float = 0.30               # opacity of the pass shading on SYM-H
    MARK_TIMES: bool = True                 # dotted vertical line at each ORBIT_TIMES

    # ---- figure -------------------------------------------------------------
    FONT_SIZE: float = 18.0
    LINE_W: float = 3
    SIDE_LABEL_PAD: float = 95.0            # points: panel name, left of the y label
    FIG_W: float = 15.0
    PANEL_H: float = 3.6
    SYMH_H: float = 2.8
    OUTPUT_DIR: str = "figures"
    OUTPUT: str = ""                        # empty = automatic name
    DPI: int = 200
    SHOW: bool = True


#%%
# =============================================================================
# SECTION 2 - FILES: LOCAL COPY OR DOWNLOAD
# =============================================================================
SPDF_MAGEIS = "https://spdf.gsfc.nasa.gov/pub/data/rbsp/rbsp{p}/l3/ect/mageis/sectors/rel04/{y}/"
OMNI_URL = "https://cdaweb.gsfc.nasa.gov/istp_public/data/omni/hro_1min/{y}/"
_UA = {"User-Agent": "Mozilla/5.0 (vap_flux_vs_L.py)"}
_LISTING = {}


def version_key(name):
    m = re.search(r"_v(\d+(?:\.\d+)*)\.cdf$", str(name))
    return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)


def _http(url, timeout):
    return urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=timeout)


def download(url, dest, timeout, tries=6):
    """Download to dest.part (resumed after an interruption), then rename."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print(f"    downloading {url}", flush=True)
    for k in range(1, tries + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        hdr = dict(_UA, **({"Range": f"bytes={have}-"} if have else {}))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=timeout) as r:
                if have and r.status != 206:
                    have = 0
                with open(tmp, "ab" if have else "wb") as fh:
                    while True:
                        blk = r.read(1 << 18)
                        if not blk:
                            break
                        fh.write(blk)
            tmp.replace(dest)
            print(f"    -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return dest
        except Exception as err:
            if k == tries:
                raise
            print(f"    interrupted ({type(err).__name__}: {err}); retry {k + 1}/{tries}", flush=True)
            time.sleep(3 * k)


def find_or_download(local_dir, pattern, url_dir, cfg, what):
    """Newest local file matching `pattern` (glob), else download it from url_dir."""
    local_dir = Path(local_dir).expanduser()
    cands = [f for f in local_dir.rglob(pattern) if f.stat().st_size > 0] if local_dir.exists() else []
    if cands:
        return max(cands, key=lambda f: version_key(f.name))
    if not cfg.DOWNLOAD:
        warnings.warn(f"{what}: no local file '{pattern}' in {local_dir} and DOWNLOAD is off.")
        return None
    try:
        if url_dir not in _LISTING:
            with _http(url_dir, cfg.HTTP_TIMEOUT) as r:
                html = r.read().decode("utf-8", "replace")
            _LISTING[url_dir] = sorted(set(re.findall(r'href="(?:[^"]*/)?([^"/?#]+\.cdf)"', html)))
        rx = re.compile("^" + re.escape(pattern).replace(r"\*", ".*") + "$")
        names = [n for n in _LISTING[url_dir] if rx.match(n)]
        if not names:
            warnings.warn(f"{what}: no file matching '{pattern}' in {url_dir}")
            return None
        name = max(names, key=version_key)
        return download(url_dir + name, local_dir / name, cfg.HTTP_TIMEOUT)
    except Exception as err:
        warnings.warn(f"{what}: NOT downloaded ({type(err).__name__}: {err})")
        return None


#%%
# =============================================================================
# SECTION 3 - READ DATA
# =============================================================================
def _cdflib():
    try:
        import cdflib
        return cdflib
    except ImportError:
        raise ImportError("This script needs cdflib:  pip install cdflib")


def clean(a):
    a = np.asarray(a, dtype=float)
    return np.where(np.isfinite(a) & (a > -1e30) & (a < 1e30), a, np.nan)


def to_tea(F, ne, na):
    """Flux array -> [time, energy, alpha]."""
    F = np.asarray(F, dtype=float)
    if F.shape[1:] == (ne, na):
        return F
    if F.shape[1:] == (na, ne):
        return np.swapaxes(F, 1, 2)
    raise ValueError(f"MagEIS flux shape {F.shape} does not match energy {ne} x alpha {na}.")


def load_mageis(cfg, start, end):
    """
    MagEIS of [start, end): DataFrame indexed by time with columns
    R [Re], L, and 'flux_<E>' for each panel (1/(cm2 s sr MeV), PA-averaged).
    Also returns {requested E: channel E used}.
    """
    cdflib = _cdflib()
    p = cfg.PROBE.lower()
    frames, used = [], {}
    day = datetime(start.year, start.month, start.day)
    while day < end:
        path = find_or_download(Path(cfg.RBSP_DIR) / f"rbsp{p}" / "mageis",
                                f"rbsp{p}_rel04_ect-mageis-l3_{day:%Y%m%d}_v*.cdf",
                                SPDF_MAGEIS.format(p=p, y=day.year), cfg,
                                f"MagEIS RBSP-{p.upper()} {day:%Y-%m-%d}")
        day += timedelta(days=1)
        if path is None:
            continue
        c = cdflib.CDF(str(path))
        names = set(c.cdf_info().zVariables)
        fname = next((n for n in cfg.MAGEIS_FLUX_VARS if n in names), None)
        if fname is None:
            raise KeyError(f"{path.name}: none of {cfg.MAGEIS_FLUX_VARS}")
        t = pd.DatetimeIndex(pd.to_datetime(cdflib.cdfepoch.to_datetime(c.varget("Epoch"))))
        E = clean(c.varget("FEDU_Energy"))
        E = E.ravel() if E.ndim == 1 else np.nanmedian(E, axis=0)
        A = clean(c.varget("FEDU_Alpha")).ravel()
        F = to_tea(clean(c.varget(fname)), len(E), len(A))
        sel = np.abs(A - cfg.PA_CENTER) <= cfg.PA_HALF
        pos = clean(c.varget("Position"))                       # km, geocentric
        d = pd.DataFrame({"R": np.linalg.norm(pos, axis=1) / 6371.2,
                          "L": clean(c.varget(cfg.L_VAR))}, index=t)
        d.loc[~((d["L"] > 0) & (d["L"] < 50)), "L"] = np.nan
        logE = np.log(np.where(E > 0, E, np.nan))
        for e_req, _ in MAGEIS_PANELS:
            ie = int(np.nanargmin(np.abs(logE - np.log(e_req))))   # closest channel in log(E)
            used[e_req] = float(E[ie])
            sub = F[:, ie, :][:, sel]
            sub = np.where(sub > 0, sub, np.nan)            # fill / negative -> NaN
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                fl = np.nanmean(sub, axis=1) * 1.0e3             # /keV -> /MeV
            if cfg.FLUX_FLOOR is not None:
                fl[fl < cfg.FLUX_FLOOR] = np.nan
            d[f"flux_{e_req:g}"] = fl
        frames.append(d)
        if len(frames) == 1:
            print(f"  MagEIS RBSP-{p.upper()}: flux var '{fname}', pitch bins "
                  f"{np.round(A[sel], 1).tolist()} deg, L var '{cfg.L_VAR}'")
    if not frames:
        raise RuntimeError("No MagEIS file could be read or downloaded.")
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    print("  MagEIS channels used: " +
          ", ".join(f"{k:g} keV -> {v:g} keV" for k, v in used.items()))
    return df[(df.index >= start) & (df.index < end)], used


def load_symh(cfg, start, end):
    """SYM-H [nT] (OMNI HRO 1 min) for [start, end)."""
    cdflib = _cdflib()
    parts = []
    cur = datetime(start.year, start.month, 1)
    while cur < end:
        path = find_or_download(cfg.OMNI_DIR, f"omni_hro_1min_{cur:%Y%m}01_v*.cdf",
                                OMNI_URL.format(y=cur.year), cfg, f"OMNI {cur:%Y-%m}")
        if path is not None:
            c = cdflib.CDF(str(path))
            t = pd.DatetimeIndex(pd.to_datetime(cdflib.cdfepoch.to_datetime(c.varget("Epoch"))))
            v = np.asarray(c.varget("SYM_H"), dtype=float).ravel()
            parts.append(pd.Series(np.where(np.abs(v) < 9999, v, np.nan), index=t))
        cur = datetime(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
    if not parts:
        warnings.warn("No SYM-H data: panel (a) is left empty.")
        return None
    s = pd.concat(parts).sort_index()
    return s[(s.index >= start) & (s.index < end)]


#%%
# =============================================================================
# SECTION 4 - ORBITS: APOGEE -> PERIGEE -> APOGEE CONTAINING EACH TIME
# =============================================================================
def extrema(r, kind, half_window_min=180):
    """Times of local maxima ('max') or minima ('min') of a 1-min series r."""
    win = 2 * half_window_min + 1
    roll = r.rolling(win, center=True, min_periods=half_window_min)
    ref = roll.max() if kind == "max" else roll.min()
    hit = r.index[(r == ref) & r.notna()]
    out = []
    for t in hit:                                   # keep one per extremum
        if not out or (t - out[-1]) > pd.Timedelta(minutes=half_window_min):
            out.append(t)
    return pd.DatetimeIndex(out)


def find_orbits(df, times):
    """
    For each time: (apogee before, perigee, apogee after) of the orbit that
    contains it.  Returns a list of dicts.
    """
    r = df["R"].resample("1min").mean().interpolate(limit=30)
    apo = extrema(r, "max")
    orbits = []
    for T in times:
        T = pd.Timestamp(T)
        before, after = apo[apo <= T], apo[apo > T]
        if before.empty or after.empty:
            warnings.warn(f"{T}: no apogee found before/after it in the loaded data: skipped.")
            continue
        a0, a1 = before[-1], after[0]
        p = r[a0:a1].idxmin()
        orbits.append(dict(T=T, a0=a0, p=p, a1=a1))
        print(f"  orbit of {T:%d/%m %H:%M}: apogee {a0:%d/%m %H:%M} (R={r[a0]:.2f}) -> "
              f"perigee {p:%d/%m %H:%M} (R={r[p]:.2f}) -> apogee {a1:%d/%m %H:%M} (R={r[a1]:.2f})")
    return orbits


def passes_of(orbits):
    """Inbound / outbound passes with label and line style; colors in order."""
    out = []
    both = len(PASS_KINDS) > 1
    for j, o in enumerate(orbits):
        for k, (kind, t0, t1, ls) in enumerate((("inbound", o["a0"], o["p"], INBOUND_LS),
                                                 ("outbound", o["p"], o["a1"], OUTBOUND_LS))):
            if kind not in PASS_KINDS:
                continue
            kind_txt = f"{kind:<8s} " if both else ""
            out.append(dict(kind=kind, t0=t0, t1=t1, ls=ls, T=o["T"],
                            color=LINE_COLORS[(2 * j + k) % len(LINE_COLORS)],
                            label=f"{o['T']:%d/%m} {kind_txt}{t0:%H:%M}–{t1:%H:%M}"))
    return out


def pass_profile(df, col, ps, cfg):
    """Flux vs L of one pass: median per L bin (L_BIN > 0) or native samples."""
    d = df.loc[ps["t0"]:ps["t1"], ["L", col]].dropna()
    d = d[d[col] > 0]
    if d.empty:
        return np.array([]), np.array([])
    if cfg.L_BIN and cfg.L_BIN > 0:
        b = (np.floor(d["L"] / cfg.L_BIN) + 0.5) * cfg.L_BIN
        g = d.groupby(b)[col].median()
        return g.index.to_numpy(float), g.to_numpy(float)
    return d["L"].to_numpy(float), d[col].to_numpy(float)


#%%
# =============================================================================
# SECTION 5 - FIGURE
# =============================================================================
def make_figure(cfg, df, used, symh, passes, sym_range):
    fs = cfg.FONT_SIZE
    plt.rcParams.update({"font.size": fs, "axes.labelsize": fs, "xtick.labelsize": fs,
                         "ytick.labelsize": fs, "legend.fontsize": 0.8 * fs})
    n = len(MAGEIS_PANELS)
    hr = ([cfg.SYMH_H] if cfg.SYMH_ON else []) + [cfg.PANEL_H] * n
    fig = plt.figure(figsize=(cfg.FIG_W, sum(hr) + 1.0), layout="constrained")
    gs = fig.add_gridspec(len(hr), 1, height_ratios=hr)
    letters = iter("abcdefghij")
    k = 0

    # ---- (a) SYM-H ----------------------------------------------------------
    if cfg.SYMH_ON:
        ax = fig.add_subplot(gs[0])
        k = 1
        if symh is not None and not symh.empty:
            ax.plot(symh.index, symh.to_numpy(), "k", lw=1.5)
        for ps in passes:
            ax.axvspan(ps["t0"], ps["t1"], color=ps["color"], alpha=cfg.SHADE_ALPHA, lw=0)
        if cfg.MARK_TIMES:
            for T in sorted({ps["T"] for ps in passes}):
                ax.axvline(T, color="k", ls=":", lw=1.5)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlim(*sym_range)
        ax.set_ylim(*cfg.SYMH_LIMITS)
        ax.set_ylabel("SYM-H [nT]")
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.set_xlabel(f"UT ({sym_range[0]:%Y})")
        ax.annotate(f"({next(letters)}) SYM-H", xy=(0, 0.5), xycoords="axes fraction",
                    xytext=(-cfg.SIDE_LABEL_PAD, 0), textcoords="offset points",
                    rotation=90, ha="right", va="center", fontweight="bold")

    # ---- (b)... flux vs L ---------------------------------------------------
    axes = []
    for i, (e_req, ylim) in enumerate(MAGEIS_PANELS):
        ax = fig.add_subplot(gs[k + i], sharex=axes[0] if axes else None)
        axes.append(ax)
        col = f"flux_{e_req:g}"
        for ps in passes:
            L, f = pass_profile(df, col, ps, cfg)
            vis = (L >= cfg.L_RANGE[0] - cfg.L_BIN) & (L <= cfg.L_RANGE[1] + cfg.L_BIN)
            L, f = L[vis], f[vis]                      # automatic y limits from the visible L only
            if L.size:
                ax.plot(L, f, color=ps["color"], ls=ps["ls"], lw=cfg.LINE_W,
                        label=ps["label"] if i == 0 else None)
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_xlim(*cfg.L_RANGE)
        ax.grid(True, which="major", alpha=0.3)
        ax.set_ylabel("Flux\n[cm$^{-2}$s$^{-1}$sr$^{-1}$MeV$^{-1}$]")
        e_used = used.get(e_req, e_req)
        name = f"MagEIS {e_used:g} keV"                 # energy of the channel used
        ax.annotate(f"({next(letters)}) {name}", xy=(0, 0.5), xycoords="axes fraction",
                    xytext=(-cfg.SIDE_LABEL_PAD, 0), textcoords="offset points",
                    rotation=90, ha="right", va="center", fontweight="bold")
        if i < n - 1:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("L*" if cfg.L_VAR.lower() == "l_star" else "L")
    kinds = " / ".join(PASS_KINDS) if len(PASS_KINDS) < 2 else ""
    fig.legend(loc="outside right center",
               title=f"RBSP-{cfg.PROBE.upper()} {kinds} passes (UT)".replace("  ", " "),
               frameon=False, prop={"family": "monospace", "size": 0.75 * fs})
    return fig


#%%
# =============================================================================
# SECTION 6 - MAIN
# =============================================================================
def parse_args(cfg):
    p = argparse.ArgumentParser(description="MagEIS flux vs L for selected passes + SYM-H")
    p.add_argument("--probe", help="a or b")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--output", help="output file name")
    p.add_argument("--no-show", action="store_true")
    a, _ = p.parse_known_args()                 # ignores extra args (Jupyter/Spyder)
    if a.probe:
        cfg = replace(cfg, PROBE=a.probe.strip().lower())
    if a.no_download:
        cfg = replace(cfg, DOWNLOAD=False)
    if a.output:
        cfg = replace(cfg, OUTPUT=a.output)
    if a.no_show:
        cfg = replace(cfg, SHOW=False)
    if cfg.PROBE not in ("a", "b"):
        raise ValueError(f"PROBE must be 'a' or 'b' (got {cfg.PROBE!r}).")
    return cfg


def main():
    cfg = parse_args(Config())
    times = sorted(pd.Timestamp(t) for t in ORBIT_TIMES)
    # load one orbit (~9 h) and a margin around the times, to find the apogees
    start = (times[0] - pd.Timedelta(hours=14)).to_pydatetime()
    end = (times[-1] + pd.Timedelta(hours=14)).to_pydatetime()
    print(f"RBSP-{cfg.PROBE.upper()} | MagEIS {start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M} UT")
    df, used = load_mageis(cfg, start, end)
    orbits = find_orbits(df, times)
    if not orbits:
        raise RuntimeError("No orbit found for ORBIT_TIMES.")
    passes = passes_of(orbits)

    if cfg.SYMH_RANGE is not None:
        sym_range = tuple(pd.Timestamp(x) for x in cfg.SYMH_RANGE)
    else:
        sym_range = (min(o["a0"] for o in orbits).floor("D"),
                     max(o["a1"] for o in orbits).ceil("D"))
    symh = load_symh(cfg, sym_range[0].to_pydatetime(), sym_range[1].to_pydatetime()) \
        if cfg.SYMH_ON else None

    fig = make_figure(cfg, df, used, symh, passes, sym_range)
    out_dir = Path(cfg.OUTPUT_DIR).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (cfg.OUTPUT or f"rbsp{cfg.PROBE}_mageis_flux_vs_L_"
                                     f"{times[0]:%Y%m%d}_{times[-1]:%Y%m%d}.png")
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    print(f"Figure saved successfully: {path.resolve()}")
    if cfg.SHOW:
        plt.show()
    return fig


if __name__ == "__main__":
    main()

# %%
