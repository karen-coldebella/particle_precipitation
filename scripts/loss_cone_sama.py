#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
loss_cone_sama.py
=================
Quick look at the loss cone over the South Atlantic Magnetic Anomaly (SAMA),
on a fixed geographic grid, at the altitudes listed in ALTITUDES. IGRF-14 only
(no external field), via ppigrf.

For every grid point P at altitude h:

    1. B_P = |B| at P
    2. Trace the field line both ways (RK4) down to the atmospheric boundary
       (ATM_ALT = 100 km) and take |B| at the two footpoints:
           B_local  -> footpoint in the same hemisphere as P (the closer one)
           B_conj   -> footpoint in the conjugate hemisphere
    3. Loss cone angles (first adiabatic invariant):
           alpha_local = asin( sqrt(B_P / B_local) )
           alpha_conj  = asin( sqrt(B_P / B_conj ) )
           alpha_LC    = max(alpha_local, alpha_conj)
                       = asin( sqrt(B_P / min(B_local, B_conj)) )
       alpha_LC is the (bounce) loss cone: a particle with pitch angle
       alpha < alpha_LC at P reaches 100 km in at least one hemisphere.

At h = 100 km, P itself is the local footpoint, so alpha_local = 90 deg
trivially; the useful number there is alpha_conj: the pitch angle needed at
100 km over the SAMA to make it down to 100 km at the conjugate point.

Simplifications (it is meant as a rough picture):
    * geocentric spherical Earth, R_E = 6371.2 km (altitude = r - R_E);
      the geodetic/geocentric altitude difference is at most ~20 km;
    * internal field only (IGRF-14), fixed epoch.

Run:
    python loss_cone_sama.py
Outputs go to results_loss_cone_sama/ (CSV + PNG).
"""
#%%
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import ppigrf

#%%
# ============================================================
# PARAMETERS
# ============================================================

DATE = dt.datetime(2015, 6, 1)

ALTITUDES = [400.0, 820.0]      # km
ATM_ALT = 100.0                 # atmospheric boundary [km]

# SAMA region
LAT_MIN, LAT_MAX = -60.0, 10.0
LON_MIN, LON_MAX = -100.0, 20.0
GRID_STEP = 2.0                 # deg

RE = 6371.2                     # km (IGRF reference radius)

# Field-line integration (fixed-step RK4, step grows with altitude)
DS_MIN = 5.0                    # km, step near the ground
DS_FRAC = 0.01                  # step = DS_MIN + DS_FRAC * altitude
MAX_STEPS = 20_000

OUTPUT_DIR = Path(__file__).resolve().parent / "results_loss_cone_sama"
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# MAGNETIC FIELD (vectorized, Cartesian geocentric)
# ============================================================

def sph_to_cart(r, lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([r * np.cos(lat) * np.cos(lon),
                     r * np.cos(lat) * np.sin(lon),
                     r * np.sin(lat)], axis=-1)


def cart_to_sph(xyz):
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    r = np.sqrt(x**2 + y**2 + z**2)
    lat = np.degrees(np.arcsin(z / r))
    lon = np.degrees(np.arctan2(y, x))
    return r, lat, lon


def field_cart(xyz):
    """IGRF-14 field [nT] in Cartesian geocentric coordinates, shape (N, 3)."""
    r, lat, lon = cart_to_sph(xyz)
    Br, Bt, Bp = ppigrf.igrf_gc(r, 90.0 - lat, lon, DATE)
    Br, Bt, Bp = Br[0], Bt[0], Bp[0]

    th, ph = np.radians(90.0 - lat), np.radians(lon)
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)

    Bx = Br * st * cp + Bt * ct * cp - Bp * sp
    By = Br * st * sp + Bt * ct * sp + Bp * cp
    Bz = Br * ct - Bt * st
    return np.stack([Bx, By, Bz], axis=-1)


# ============================================================
# FIELD-LINE TRACING (all grid points at once)
# ============================================================

def trace_to_atmosphere(xyz0, direction):
    """
    Trace field lines from xyz0 (N, 3) along direction*B until r < RE+ATM_ALT.

    Returns
    -------
    xyz_foot : (N, 3) footpoint positions (NaN if not reached)
    length   : (N,)   arc length travelled [km]
    """
    r_atm = RE + ATM_ALT
    n = xyz0.shape[0]

    xyz = xyz0.copy()
    xyz_foot = np.full((n, 3), np.nan)
    length = np.zeros(n)
    active = np.ones(n, dtype=bool)

    def unit_b(p):
        B = field_cart(p)
        return direction * B / np.linalg.norm(B, axis=1, keepdims=True)

    for _ in range(MAX_STEPS):
        if not active.any():
            break

        p = xyz[active]
        r = np.linalg.norm(p, axis=1)
        ds = (DS_MIN + DS_FRAC * (r - RE))[:, None]

        k1 = unit_b(p)
        k2 = unit_b(p + 0.5 * ds * k1)
        k3 = unit_b(p + 0.5 * ds * k2)
        k4 = unit_b(p + ds * k3)
        p_new = p + ds / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        r_new = np.linalg.norm(p_new, axis=1)

        idx = np.flatnonzero(active)
        crossed = r_new < r_atm

        # Linear interpolation of the crossing point
        if crossed.any():
            f = ((r[crossed] - r_atm) / (r[crossed] - r_new[crossed]))[:, None]
            xyz_foot[idx[crossed]] = p[crossed] + f * (p_new[crossed] - p[crossed])
            length[idx[crossed]] += f[:, 0] * ds[crossed, 0]
            active[idx[crossed]] = False

        going = ~crossed
        xyz[idx[going]] = p_new[going]
        length[idx[going]] += ds[going, 0]

    return xyz_foot, length


def loss_cone(B_point, B_foot):
    ratio = np.clip(B_point / B_foot, 0.0, 1.0)
    return np.degrees(np.arcsin(np.sqrt(ratio)))


# ============================================================
# MAIN CALCULATION
# ============================================================

lats = np.arange(LAT_MIN, LAT_MAX + GRID_STEP / 2, GRID_STEP)
lons = np.arange(LON_MIN, LON_MAX + GRID_STEP / 2, GRID_STEP)
LON, LAT = np.meshgrid(lons, lats)

frames = []

for alt in ALTITUDES:
    print(f"Altitude {alt:.0f} km: tracing {LAT.size} field lines ...")

    xyz0 = sph_to_cart(RE + alt, LAT.ravel(), LON.ravel())
    B_P = np.linalg.norm(field_cart(xyz0), axis=1)

    foot_p, len_p = trace_to_atmosphere(xyz0, +1)
    foot_m, len_m = trace_to_atmosphere(xyz0, -1)

    B_p = np.linalg.norm(field_cart(np.nan_to_num(foot_p)), axis=1)
    B_m = np.linalg.norm(field_cart(np.nan_to_num(foot_m)), axis=1)
    B_p[np.isnan(foot_p[:, 0])] = np.nan
    B_m[np.isnan(foot_m[:, 0])] = np.nan

    # Local footpoint = the one reached with the shorter arc length
    local_is_p = len_p <= len_m
    B_local = np.where(local_is_p, B_p, B_m)
    B_conj = np.where(local_is_p, B_m, B_p)
    foot_conj = np.where(local_is_p[:, None], foot_m, foot_p)
    _, lat_conj, lon_conj = cart_to_sph(foot_conj)

    a_local = loss_cone(B_P, B_local)
    a_conj = loss_cone(B_P, B_conj)

    frames.append(pd.DataFrame({
        "altitude_km": alt,
        "latitude": LAT.ravel(),
        "longitude": LON.ravel(),
        "B_nT": B_P,
        "B_foot_local_nT": B_local,
        "B_foot_conj_nT": B_conj,
        "conj_foot_lat": lat_conj,
        "conj_foot_lon": lon_conj,
        "LC_local_deg": a_local,
        "LC_conj_deg": a_conj,
        "LC_deg": np.fmax(a_local, a_conj),
    }))

df = pd.concat(frames, ignore_index=True)
df.to_csv(OUTPUT_DIR / "loss_cone_sama.csv", index=False)


# ============================================================
# SUMMARY
# ============================================================

print("\nSAMA minimum of |B| and loss cone there")
for alt, d in df.groupby("altitude_km"):
    row = d.loc[d["B_nT"].idxmin()]
    print(f"  {alt:5.0f} km: B_min = {row.B_nT:7.0f} nT at "
          f"({row.latitude:+.0f}, {row.longitude:+.0f})  |  "
          f"LC_local = {row.LC_local_deg:5.1f}  "
          f"LC_conj = {row.LC_conj_deg:5.1f}  "
          f"LC = {row.LC_deg:5.1f} deg")


# ============================================================
# MAPS
# ============================================================

def grid(d, col):
    return d[col].to_numpy().reshape(LAT.shape)


def draw(ax, field, title, cmap, levels, label):
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    cf = ax.contourf(LON, LAT, field, levels=levels, cmap=cmap,
                     extend="both", transform=ccrs.PlateCarree())
    cs = ax.contour(LON, LAT, field, levels=levels[::2], colors="k",
                    linewidths=0.4, transform=ccrs.PlateCarree())
    ax.clabel(cs, fontsize=7, fmt="%g")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, alpha=0.5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = gl.right_labels = False
    ax.set_title(title, fontsize=11)
    plt.colorbar(cf, ax=ax, shrink=0.85, label=label)


def b_levels(d, step=1000.0):
    """Contour levels for |B| that cover the data at this altitude."""
    lo = np.floor(np.nanmin(d["B_nT"]) / step) * step
    hi = np.ceil(np.nanmax(d["B_nT"]) / step) * step
    return np.arange(lo, hi + step / 2, step)


# One row per altitude in ALTITUDES (no hard-coded altitudes here)
fig, axes = plt.subplots(
    len(ALTITUDES), 2, figsize=(14, 5 * len(ALTITUDES)),
    constrained_layout=True, squeeze=False,
    subplot_kw={"projection": ccrs.PlateCarree()},
)

for row, alt in enumerate(ALTITUDES):
    d = df[df.altitude_km == alt]

    draw(axes[row, 0], grid(d, "B_nT"), f"|B| at {alt:.0f} km",
         "viridis", b_levels(d), "nT")

    if alt <= ATM_ALT:
        # P is already the local footpoint: only the conjugate side matters
        col = "LC_conj_deg"
        title = f"Loss cone at {alt:.0f} km (conjugate hemisphere)"
    else:
        col = "LC_deg"
        title = f"Loss cone at {alt:.0f} km  [asin sqrt(B / min(B_foot))]"
    draw(axes[row, 1], grid(d, col), title,
         "magma", np.arange(30, 91, 5), "deg")

fig.suptitle(f"SAMA loss cone, IGRF-14, {DATE:%Y-%m-%d}, "
             f"atmosphere at {ATM_ALT:.0f} km", fontsize=13)

fig.savefig(OUTPUT_DIR / "loss_cone_sama.png", dpi=200, bbox_inches="tight")
print(f"\nSaved: {OUTPUT_DIR}")
plt.show()

# %%
