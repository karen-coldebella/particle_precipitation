#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vap_emfisis_mageis.py
=====================
Multi-panel figure of ONE Van Allen Probe (RBSP-A or RBSP-B, Config.PROBE):

    (a) electron density                 EMFISIS L4 density            [cm^-3]
    (b) BuBu  (magnetic PSD, u axis)     EMFISIS L2 WFR spectral-matrix-diagonal [nT^2/Hz]
    (c) theta_k  (wave-normal angle)     EMFISIS L4 WNA survey, 'thsvd' [deg]
    (d) E parallel PSD                   EMFISIS L4 WNA survey, 'ez'    [mV^2/m^2/Hz]
    (e) ellipticity                      EMFISIS L4 WNA survey, 'ellsvd' [-1 .. 1]
    (f) electron flux 30-1000 keV        ECT-MagEIS L3 sectors, FEDU_CORR, 90 +/- 20 deg
                                         [1/(cm2 s sr MeV)]

    x axis: UT, with L* and MLT written below each time tick (from the MagEIS file:
    L* = 'L_star', IGRF + OP77Q, 90 deg particles; MLT = 'MLT').

    On the wave spectrograms (b-e) the lines 0.1, 0.5 and 1.0 fce are drawn
    (fce = 28 Hz/nT * |B|, |B| from 'Buvw' of the WNA survey file).

    theta_k and ellipticity are only meaningful where there is a wave: they are
    masked (grey) where the magnetic power 'bsum' < WNA_MIN_BSUM or the planarity
    'plansvd' < WNA_MIN_PLANARITY (both set in the configuration).

Data are downloaded from SPDF (https://spdf.gsfc.nasa.gov/pub/data/rbsp/) the first
time and kept locally:
    EMFISIS -> <EMFISIS_DIR>/rbsp<p>/<product>/<year>/...
    MagEIS  -> <RBSP_DIR>/rbsp<p>/mageis/<year>/...   (same folder as vap_proba_Lshell.py)

Usage
-----
    python vap_emfisis_mageis.py
    python vap_emfisis_mageis.py --probe a
    python vap_emfisis_mageis.py --start 2015-06-24T03:00 --end 2015-06-24T15:00
    python vap_emfisis_mageis.py --no-download --no-show

Required packages: numpy, pandas, matplotlib, cdflib.
All times are UTC.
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
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter


#%%
# =============================================================================
# SECTION 1 - CONFIGURATION  (edit here)
# =============================================================================
@dataclass
class Config:
    # ---- probe and period (END is exclusive) --------------------------------
    PROBE: str = "a"                        # "a" or "b"
    START: datetime = datetime(2015, 6, 25, 5, 0)
    END: datetime = datetime(2015, 6, 25, 17, 0)

    # ---- panels, top to bottom (remove / reorder freely) ---------------------
    #   "density", "bubu", "thetak", "ez", "ellipticity", "mageis"
    PANELS: tuple = ("density", "bubu", "thetak", "ez", "ellipticity", "mageis")

    # ---- data folders / download --------------------------------------------
    EMFISIS_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/RBSP_EMFISIS"
    RBSP_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/RBSP_ECT"
    DOWNLOAD: bool = True                   # download missing files from SPDF

    # ---- waves --------------------------------------------------------------
    FREQ_RANGE: tuple = (20.0, 12000.0)     # Hz, y axis of the wave panels
    FCE_FRACTIONS: tuple = (0.1, 0.5, 1.0)  # lines n * fce on the wave panels (() = none)
    FCE_LINE_STYLE: tuple = (("color", "w"), ("lw", 1.8), ("ls", "--"))
    # theta_k / ellipticity are masked where the wave is too weak / not planar:
    WNA_MIN_BSUM: Optional[float] = 1e-8    # nT^2/Hz  (None = no power mask)
    WNA_MIN_PLANARITY: Optional[float] = 0.5  # (None = no planarity mask)

    # ---- MagEIS -------------------------------------------------------------
    MAGEIS_E_RANGE: tuple = (30.0, 1000.0)  # keV, channels whose centroid is inside
    MAGEIS_FLUX_VARS: tuple = ("FEDU_CORR", "FEDU")   # first one present is used
    PA_CENTER: float = 90.0                 # local pitch angle (deg) ...
    PA_HALF: float = 20.0                   # ... +/- this half-width is averaged

    # ---- color scales (log10 of the quantity; None = automatic 1-99.5 %) -----
    BUBU_LOG: tuple = (-9.0, -4.0)          # log10 nT^2/Hz
    EZ_LOG: tuple = (-8.0, -2.0)            # log10 mV^2/m^2/Hz
    MAGEIS_LOG: tuple = (3.0, 9.0)          # log10 1/(cm2 s sr MeV)
    THETAK_RANGE: tuple = (0.0, 90.0)       # deg
    ELL_RANGE: tuple = (-1.0, 1.0)
    DENSITY_RANGE: tuple = (None, None)     # cm^-3 (log y axis); None = automatic
    DENSITY_GAP_MIN: float = 2.0            # minutes: no line drawn across longer gaps
    CMAP: str = "jet"
    CMAP_ELL: str = "bwr"

    # ---- x axis -------------------------------------------------------------
    TICK_HOURS: float = 2.0                 # one tick (UT, L*, MLT) every ... hours
    EPHEM_LABEL_PAD: float = 45.0           # points: "UT / L* / MLT" left of the first tick

    # ---- figure -------------------------------------------------------------
    FONT_SIZE: float = 16.0
    FIG_W: float = 14.0
    PANEL_H: float = 2.6
    DENSITY_H: float = 2.0
    OUTPUT_DIR: str = "figures"
    OUTPUT: str = ""                        # empty = automatic name
    DPI: int = 200
    SHOW: bool = True


#%%
# =============================================================================
# SECTION 2 - FILES: LOCAL COPY OR DOWNLOAD FROM SPDF
# =============================================================================
SPDF = "https://spdf.gsfc.nasa.gov/pub/data/rbsp"
# product key -> (SPDF sub-path below rbsp<p>/, local base folder attr, local sub-folder)
PRODUCTS = {
    "density": ("l4/emfisis/density", "EMFISIS_DIR", "density"),
    "wna":     ("l4/emfisis/wna-survey", "EMFISIS_DIR", "wna-survey"),
    "wfr":     ("l2/emfisis/wfr/spectral-matrix-diagonal", "EMFISIS_DIR",
                "wfr-spectral-matrix-diagonal"),
    "mageis":  ("l3/ect/mageis/sectors/rel04", "RBSP_DIR", "mageis"),
}
_UA = {"User-Agent": "Mozilla/5.0 (vap_emfisis_mageis.py)"}
_LISTING = {}


def version_key(name):
    """'..._v1.5.17.cdf' -> (1, 5, 17), so that the highest version sorts last."""
    m = re.search(r"_v(\d+(?:\.\d+)*)\.cdf$", str(name))
    return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)


def _http(url, timeout=60):
    req = urllib.request.Request(url, headers=_UA)
    return urllib.request.urlopen(req, timeout=timeout)


def download(url, dest, tries=4):
    """Download `url` to `dest` (via .part), retrying on network errors."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for k in range(1, tries + 1):
        try:
            t0 = time.time()
            with _http(url, 180) as resp, open(tmp, "wb") as fh:
                while True:
                    blk = resp.read(1 << 20)
                    if not blk:
                        break
                    fh.write(blk)
            tmp.replace(dest)
            print(f"    downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB, "
                  f"{time.time() - t0:.0f} s)")
            return dest
        except Exception as err:
            if k == tries:
                raise
            print(f"    download failed ({type(err).__name__}: {err}); retry {k}/{tries - 1}")
            time.sleep(5 * k)


def get_file(cfg, product, day):
    """Local CDF of (product, probe, day); downloaded from SPDF if missing."""
    sub, base_attr, local = PRODUCTS[product]
    p = cfg.PROBE.lower()
    base = Path(getattr(cfg, base_attr)).expanduser() / f"rbsp{p}" / local
    date = f"{day:%Y%m%d}"
    cands = [f for f in base.rglob(f"*_{date}_v*.cdf") if f.stat().st_size > 0] if base.exists() else []
    if cands:
        return max(cands, key=lambda f: version_key(f.name))
    if not cfg.DOWNLOAD:
        warnings.warn(f"{product} RBSP-{p.upper()} {day:%Y-%m-%d}: no local file and DOWNLOAD is off.")
        return None
    url_dir = f"{SPDF}/rbsp{p}/{sub}/{day:%Y}/"
    try:
        if url_dir not in _LISTING:
            with _http(url_dir) as resp:
                html = resp.read().decode("utf-8", "replace")
            _LISTING[url_dir] = re.findall(r'href="([^"?#/]*\.cdf)"', html)
        names = [n for n in _LISTING[url_dir] if f"_{date}_v" in n]
        if not names:
            warnings.warn(f"{product} RBSP-{p.upper()} {day:%Y-%m-%d}: no file in {url_dir}")
            return None
        name = max(names, key=version_key)
        return download(url_dir + name, base / f"{day:%Y}" / name)
    except Exception as err:
        warnings.warn(f"{product} RBSP-{p.upper()} {day:%Y-%m-%d}: download failed "
                      f"({type(err).__name__}: {err})")
        return None


def days_of(cfg):
    day = datetime(cfg.START.year, cfg.START.month, cfg.START.day)
    last = cfg.END - timedelta(seconds=1)
    while day <= datetime(last.year, last.month, last.day):
        yield day
        day += timedelta(days=1)


#%%
# =============================================================================
# SECTION 3 - READ CDF VARIABLES
# =============================================================================
def _cdflib():
    try:
        import cdflib
        return cdflib
    except ImportError:
        raise ImportError("This script needs cdflib:  pip install cdflib")


def clean(a):
    """Float array with CDF fill values (-1e31 ...) -> NaN."""
    a = np.asarray(a, dtype=float)
    return np.where(np.isfinite(a) & (a > -1e30) & (a < 1e30), a, np.nan)


def read_vars(cfg, product, names, epoch="Epoch"):
    """
    Read `names` from every daily file of `product` in [START, END), concatenated
    in time and cut to the period.  Returns (DatetimeIndex, {name: array}); time-
    independent variables (one record) are returned once.  ({} if no file.)
    """
    cdflib = _cdflib()
    times, cols, static = [], {n: [] for n in names}, {}
    for day in days_of(cfg):
        path = get_file(cfg, product, day)
        if path is None:
            continue
        c = cdflib.CDF(str(path))
        t = pd.DatetimeIndex(pd.to_datetime(cdflib.cdfepoch.to_datetime(c.varget(epoch))))
        for n in names:
            v = c.varget(n)
            v = np.asarray(v) if v is not None else np.array([])
            if v.ndim >= 1 and v.shape[0] == len(t) and len(t) > 1:
                cols[n].append(v)
            else:
                static[n] = v
        times.append(t)
    if not times:
        return None, {}
    t = times[0].append(times[1:]) if len(times) > 1 else times[0]
    keep = (t >= cfg.START) & (t < cfg.END)
    out = {n: np.concatenate(v)[keep] for n, v in cols.items() if v}
    out.update(static)
    return t[keep], out


#%%
# =============================================================================
# SECTION 4 - LOAD EACH DATA SET
# =============================================================================
def load_density(cfg):
    t, v = read_vars(cfg, "density", ["density"])
    if t is None:
        return None
    return pd.Series(clean(v["density"]), index=t, name="density").dropna()


def load_wfr(cfg):
    t, v = read_vars(cfg, "wfr", ["BuBu", "WFR_frequencies"])
    if t is None:
        return None
    return dict(t=t, f=clean(v["WFR_frequencies"]).ravel(), bubu=clean(v["BuBu"]))


def load_wna(cfg):
    names = ["thsvd", "ellsvd", "ez", "bsum", "plansvd", "Buvw", "WFR_frequencies"]
    t, v = read_vars(cfg, "wna", names)
    if t is None:
        return None
    th, ell = clean(v["thsvd"]), clean(v["ellsvd"])
    mask = np.zeros(th.shape, dtype=bool)
    if cfg.WNA_MIN_BSUM is not None:
        mask |= ~(clean(v["bsum"]) >= cfg.WNA_MIN_BSUM)
    if cfg.WNA_MIN_PLANARITY is not None:
        mask |= ~(clean(v["plansvd"]) >= cfg.WNA_MIN_PLANARITY)
    th[mask], ell[mask] = np.nan, np.nan
    print(f"  WNA: theta_k / ellipticity masked in {100 * mask.mean():.0f}% of the "
          f"(time, frequency) cells (bsum < {cfg.WNA_MIN_BSUM}, planarity < {cfg.WNA_MIN_PLANARITY})")
    bmag = np.linalg.norm(clean(v["Buvw"]), axis=1)              # nT
    return dict(t=t, f=clean(v["WFR_frequencies"]).ravel(), thetak=th, ell=ell,
                ez=clean(v["ez"]), fce=28.0 * bmag)              # fce [Hz] = 28 Hz/nT * |B|


def to_tea(F, nt, ne, na):
    """Flux array -> [time, energy, alpha] using the known sizes."""
    F = np.asarray(F, dtype=float)
    if F.shape[1:] == (ne, na):
        return F
    if F.shape[1:] == (na, ne):
        return np.swapaxes(F, 1, 2)
    raise ValueError(f"MagEIS flux shape {F.shape} does not match {nt} x {ne} x {na}.")


def load_mageis(cfg):
    """MagEIS spectrogram (90 +/- PA_HALF deg) and ephemeris (L*, MLT)."""
    cdflib = _cdflib()
    probe_file = next((get_file(cfg, "mageis", d) for d in days_of(cfg)), None)
    if probe_file is None:
        return None
    names = set(cdflib.CDF(str(probe_file)).cdf_info().zVariables)
    fname = next((n for n in cfg.MAGEIS_FLUX_VARS if n in names), None)
    if fname is None:
        raise KeyError(f"MagEIS: none of {cfg.MAGEIS_FLUX_VARS} in {probe_file.name}")
    pad = timedelta(minutes=30)                  # margin: L*/MLT also at the first/last tick
    t, v = read_vars(replace(cfg, START=cfg.START - pad, END=cfg.END + pad), "mageis",
                     [fname, "FEDU_Energy", "FEDU_Alpha", "L_star", "MLT"])
    E = clean(v["FEDU_Energy"]).ravel() if v["FEDU_Energy"].ndim <= 1 or len(v["FEDU_Energy"]) != len(t) \
        else np.nanmedian(clean(v["FEDU_Energy"]), axis=0)
    A = clean(v["FEDU_Alpha"]).ravel()
    F = to_tea(clean(v[fname]), len(t), len(E), len(A))
    sel_a = np.abs(A - cfg.PA_CENTER) <= cfg.PA_HALF
    e0, e1 = cfg.MAGEIS_E_RANGE
    ie = [i for i in np.argsort(E) if np.isfinite(E[i]) and e0 <= E[i] <= e1]
    ie = [i for k, i in enumerate(ie) if k == 0 or E[i] != E[ie[k - 1]]]   # drop repeated energies
    sub = F[:, ie, :][:, :, sel_a]
    sub = np.where(sub > 0, sub, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        flux = np.nanmean(sub, axis=2) * 1.0e3                   # /keV -> /MeV
    print(f"  MagEIS: '{fname}', channels {np.round(E[ie], 0).tolist()} keV, "
          f"pitch bins {np.round(A[sel_a], 1).tolist()} deg")
    inside = (t >= cfg.START) & (t < cfg.END)
    return dict(t=t[inside], E=E[ie], flux=flux[inside],
                eph=dict(t=t, lstar=clean(v["L_star"]), mlt=clean(v["MLT"])))


#%%
# =============================================================================
# SECTION 5 - PLOT HELPERS
# =============================================================================
def time_edges(t, Z):
    """
    Edges of the time bins for pcolormesh and Z with an all-NaN column inserted at
    data gaps (> 1.5 x the typical cadence), so that no color is stretched over a gap.
    """
    x = mdates.date2num(t.to_pydatetime())
    dt = np.median(np.diff(x)) if len(x) > 1 else 1.0 / 1440
    gaps = np.where(np.diff(x) > 1.5 * dt)[0]
    for g in gaps[::-1]:                                          # insert NaN after each gap start
        x = np.insert(x, g + 1, x[g] + dt)
        Z = np.insert(Z, g + 1, np.nan, axis=0)
    edges = np.concatenate([[x[0] - dt / 2], (x[1:] + x[:-1]) / 2, [x[-1] + dt / 2]])
    return edges, Z


def log_edges(c):
    """Edges between log-spaced centers c (geometric midpoints)."""
    c = np.asarray(c, dtype=float)
    m = np.sqrt(c[1:] * c[:-1])
    return np.concatenate([[c[0] ** 2 / m[0]], m, [c[-1] ** 2 / m[-1]]])


def log10(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.asarray(x) > 0, np.log10(x), np.nan)


def auto(lim, data, lo=1.0, hi=99.5):
    """Replace None in (vmin, vmax) by percentiles of the finite data."""
    v = np.asarray(data, float)
    v = v[np.isfinite(v)]
    a, b = lim
    if v.size:
        a = np.percentile(v, lo) if a is None else a
        b = np.percentile(v, hi) if b is None else b
    return a, b


def spectrogram(ax, cax, t, y, Z, lim, cmap, label, ylog=True):
    edges, Zg = time_edges(t, np.asarray(Z, float))
    vmin, vmax = auto(lim, Zg)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("0.85")
    pc = ax.pcolormesh(edges, log_edges(y) if ylog else y, np.ma.masked_invalid(Zg.T),
                       cmap=cm, norm=Normalize(vmin, vmax), shading="flat", rasterized=True)
    if ylog:
        ax.set_yscale("log")
    cb = plt.colorbar(pc, cax=cax)
    cb.set_label(label)
    return pc


def fce_lines(ax, cfg, wna):
    if wna is None or not cfg.FCE_FRACTIONS:
        return
    x = mdates.date2num(wna["t"].to_pydatetime())
    style = dict(cfg.FCE_LINE_STYLE)
    for k in cfg.FCE_FRACTIONS:
        ax.plot(x, k * wna["fce"], **style)
        ax.text(1.0, k * np.nanmedian(wna["fce"]), f" {k:g} fce", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=0.75 * cfg.FONT_SIZE, clip_on=False)


def ephem_formatter(eph):
    """Tick label 'HH:MM \\n L* \\n MLT' at each time tick (interpolated)."""
    x = mdates.date2num(eph["t"].to_pydatetime())
    ls, mlt = eph["lstar"], eph["mlt"]
    ok_l, ok_m = np.isfinite(ls), np.isfinite(mlt)
    ang = np.deg2rad(mlt * 15.0)                                  # MLT: circular interpolation

    def fmt(val, _pos):
        txt = mdates.num2date(val).strftime("%H:%M")
        l = np.interp(val, x[ok_l], ls[ok_l], left=np.nan, right=np.nan) if ok_l.any() else np.nan
        if ok_m.any():
            c = np.interp(val, x[ok_m], np.cos(ang[ok_m]), left=np.nan, right=np.nan)
            s = np.interp(val, x[ok_m], np.sin(ang[ok_m]), left=np.nan, right=np.nan)
            m = (np.rad2deg(np.arctan2(s, c)) / 15.0) % 24.0
        else:
            m = np.nan
        ltxt = f"{l:.2f}" if np.isfinite(l) else "--"            # L* undefined (e.g. perigee)
        mtxt = f"{m:.1f}" if np.isfinite(m) else "--"
        return f"{txt}\n{ltxt}\n{mtxt}"
    return fmt


#%%
# =============================================================================
# SECTION 6 - FIGURE
# =============================================================================
def make_figure(cfg, dens, wfr, wna, mag):
    fs = cfg.FONT_SIZE
    plt.rcParams.update({"font.size": fs, "axes.labelsize": fs, "xtick.labelsize": fs,
                         "ytick.labelsize": fs, "axes.titlesize": fs, "legend.fontsize": fs})
    panels = list(cfg.PANELS)
    hr = [cfg.DENSITY_H if p == "density" else cfg.PANEL_H for p in panels]
    fig = plt.figure(figsize=(cfg.FIG_W, sum(hr) + 1.8), constrained_layout=True)
    gs = fig.add_gridspec(len(panels), 2, width_ratios=[1.0, 0.018], height_ratios=hr)
    axes, caxes = [], []
    for i in range(len(panels)):
        axes.append(fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None))
        caxes.append(fig.add_subplot(gs[i, 1]))
    letters = "abcdefghij"
    flab = "f [Hz]"

    for i, (p, ax, cax) in enumerate(zip(panels, axes, caxes)):
        no_data = False
        if p == "density":
            cax.axis("off")
            if dens is None or dens.empty:
                no_data = True
            else:
                xd = mdates.date2num(dens.index.to_pydatetime())
                yd = dens.to_numpy(float)
                gap = np.where(np.diff(xd) > cfg.DENSITY_GAP_MIN / 1440.0)[0]
                xd, yd = np.insert(xd, gap + 1, np.nan), np.insert(yd, gap + 1, np.nan)
                ax.plot(xd, yd, "k", lw=1.2)                     # no line across gaps
                ax.set_yscale("log")
                ax.set_ylim(*cfg.DENSITY_RANGE)
                ax.set_ylabel("n$_e$ [cm$^{-3}$]")
        elif p == "bubu":
            if wfr is None:
                no_data = True
            else:
                spectrogram(ax, cax, wfr["t"], wfr["f"], log10(wfr["bubu"]), cfg.BUBU_LOG, cfg.CMAP,
                            "log$_{10}$ B$_u$B$_u$\n[nT$^2$/Hz]")
                ax.set_ylabel(flab)
        elif p == "thetak":
            if wna is None:
                no_data = True
            else:
                spectrogram(ax, cax, wna["t"], wna["f"], wna["thetak"], cfg.THETAK_RANGE, cfg.CMAP,
                            "$\\theta_k$ [deg]")
                ax.set_ylabel(flab)
        elif p == "ez":
            if wna is None:
                no_data = True
            else:
                spectrogram(ax, cax, wna["t"], wna["f"], log10(wna["ez"]), cfg.EZ_LOG, cfg.CMAP,
                            "log$_{10}$ E$_\\parallel$\n[mV$^2$/m$^2$/Hz]")
                ax.set_ylabel(flab)
        elif p == "ellipticity":
            if wna is None:
                no_data = True
            else:
                spectrogram(ax, cax, wna["t"], wna["f"], wna["ell"], cfg.ELL_RANGE, cfg.CMAP_ELL,
                            "ellipticity")
                ax.set_ylabel(flab)
        elif p == "mageis":
            if mag is None:
                no_data = True
            else:
                spectrogram(ax, cax, mag["t"], mag["E"], log10(mag["flux"]), cfg.MAGEIS_LOG, cfg.CMAP,
                            "log$_{10}$ flux\n[cm$^{-2}$s$^{-1}$sr$^{-1}$MeV$^{-1}$]")
                ax.set_ylabel("E [keV]")
                ax.set_yticks([50, 100, 200, 500])
                ax.set_yticklabels(["50", "100", "200", "500"])
        else:
            raise ValueError(f"Unknown panel {p!r}")
        if p in ("bubu", "thetak", "ez", "ellipticity") and not no_data:
            ax.set_ylim(*cfg.FREQ_RANGE)
            fce_lines(ax, cfg, wna)
        if no_data:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center")
            cax.axis("off")
        ax.text(0.007, 0.93, f"({letters[i]})", transform=ax.transAxes, ha="left", va="top",
                fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))

    # ---- x axis: UT + L* + MLT under each tick -------------------------------
    ax = axes[-1]
    ax.set_xlim(mdates.date2num(cfg.START), mdates.date2num(cfg.END))
    ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=0, interval=1)
                               if cfg.TICK_HOURS < 1 else
                               mdates.HourLocator(interval=max(1, int(round(cfg.TICK_HOURS)))))
    ax.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=[0, 30]))
    if mag is not None:
        ax.xaxis.set_major_formatter(FuncFormatter(ephem_formatter(mag["eph"])))
        ax.annotate("UT\nL*\nMLT", xy=(0, 0), xycoords="axes fraction",
                    xytext=(-cfg.EPHEM_LABEL_PAD, -3.5 - ax.xaxis.get_tick_padding()),
                    textcoords="offset points", ha="right", va="top")
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    for a in axes[:-1]:
        a.tick_params(labelbottom=False)
    fig.align_ylabels(axes)
    fig.suptitle(f"RBSP-{cfg.PROBE.upper()}   {cfg.START:%Y-%m-%d %H:%M} - {cfg.END:%H:%M} UT")
    return fig


#%%
# =============================================================================
# SECTION 7 - MAIN
# =============================================================================
def parse_args(cfg):
    p = argparse.ArgumentParser(description="Van Allen Probe EMFISIS + MagEIS multi-panel figure")
    p.add_argument("--probe", help="a or b")
    p.add_argument("--start", help="UTC, e.g. 2015-06-24T03:00")
    p.add_argument("--end", help="UTC (exclusive)")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--output", help="output file name")
    p.add_argument("--no-show", action="store_true")
    a, _ = p.parse_known_args()                 # ignores extra args (Jupyter/Spyder)
    if a.probe:
        cfg = replace(cfg, PROBE=a.probe.strip().lower())
    if a.start:
        cfg = replace(cfg, START=datetime.fromisoformat(a.start))
    if a.end:
        cfg = replace(cfg, END=datetime.fromisoformat(a.end))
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
    print(f"RBSP-{cfg.PROBE.upper()} | {cfg.START:%Y-%m-%d %H:%M} -> {cfg.END:%Y-%m-%d %H:%M} UT")
    need = set(cfg.PANELS)
    dens = load_density(cfg) if "density" in need else None
    wfr = load_wfr(cfg) if "bubu" in need else None
    wna = load_wna(cfg) if need & {"thetak", "ez", "ellipticity", "bubu"} else None
    mag = load_mageis(cfg)                      # always: also gives L* and MLT for the x axis
    fig = make_figure(cfg, dens, wfr, wna, mag)
    out_dir = Path(cfg.OUTPUT_DIR).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (cfg.OUTPUT or f"rbsp{cfg.PROBE}_emfisis_mageis_{cfg.START:%Y%m%d_%H%M}_"
                                     f"{cfg.END:%H%M}.png")
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    print(f"Figure saved successfully: {path.resolve()}")
    if cfg.SHOW:
        plt.show()
    return fig


if __name__ == "__main__":
    main()

# %%
