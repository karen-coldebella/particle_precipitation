"""
Mapas globais PROBA-V/EPT de elétrons 500-600 keV em dois painéis, (a) e (b),
com a mesma escala e uma única barra de cores. Mesmo estilo do read_data.py.
Sem corte em e-Chi2: todos os pontos com fluxo > 0 são mostrados.
"""
#%%
import calendar
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pyIGRF14 as pyIGRF
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER
from matplotlib.colors import LinearSegmentedColormap, LogNorm

# ---- configuração ----
year, month = 2015, 6
PANELS = [("(a)", 14, 20), ("(b)", 21, 27)]   # rótulo, primeiro dia, último dia
VMIN, VMAX = 1e0, 1e7
ALT_KM = 820   # altitude do equador magnético (IGRF): a da órbita do PROBA-V
FS, FS_TITLE = 20, 24

# colunas do arquivo L1d (contando do zero)
COL_FLUX, COL_LON, COL_LAT = 9, 72, 73        # e-fl-00 (500-600 keV), Long, Lat

if sys.platform == "win32":
    PROJECT_DIR = Path("C:/Users/karen/Programas/particle_precipitation")
    FIG_PATH = PROJECT_DIR / "figures"
    EPT_DIR = PROJECT_DIR / "data" / "probaV" / f"probaV{year}" / f"probaV{year}{month:02d}"
    EXT = "dat"
else:
    PROJECT_DIR = Path("/Users/karen/Projects/particle_precipitation")
    # figuras no Google Drive; o "*" evita escrever o e-mail da conta no código
    drive = list((Path.home() / "Library" / "CloudStorage").glob(
        "GoogleDrive-*/Meu Drive/ParticlePrecipitation-Results/figures"))
    if len(drive) != 1:
        raise FileNotFoundError(
            f"Esperava 1 pasta de figuras no Google Drive, encontrei {len(drive)}. "
            "O Google Drive está aberto?")
    FIG_PATH = drive[0] / "probav_map_panels"
    EPT_DIR = PROJECT_DIR / "scripts" / "PROBAV_EPT" / f"{year}{month:02d}"
    EXT = "dat.gz"


def read_period(day1, day2):
    """Longitude, latitude e fluxo de todos os dias do período."""
    files = [EPT_DIR / f"PROBAV_EPT_{year}{month:02d}{d:02d}_L1d.{EXT}"
             for d in range(day1, day2 + 1)]
    return np.vstack([np.loadtxt(f, skiprows=25, usecols=(COL_LON, COL_LAT, COL_FLUX))
                      for f in files]).T


def magnetic_equator(alt_km=ALT_KM):
    """Latitude onde a inclinação do IGRF é mais próxima de zero."""
    lons, lats = np.arange(-180, 181, 1.0), np.arange(-30, 30.01, 0.25)
    date = year + (month - 0.5) / 12
    return lons, [lats[np.argmin([abs(pyIGRF.igrf_value(la, lo, alt_km, date)[1])
                                  for la in lats])] for lo in lons]


# YlOrRd sem o trecho mais claro; acessível para daltônicos
cmap = LinearSegmentedColormap.from_list(
    "YlOrRd_cut", plt.get_cmap("YlOrRd")(np.linspace(0.1, 1, 256)))
pc = ccrs.PlateCarree()
eq_lon, eq_lat = magnetic_equator()

fig, axes = plt.subplots(1, 2, figsize=(24, 8.6), subplot_kw={"projection": pc})
fig.subplots_adjust(left=0.045, right=0.955, top=0.93, bottom=0.2, wspace=0.09)

for i, (ax, (tag, d1, d2)) in enumerate(zip(axes, PANELS)):
    lon, lat, flux = read_period(d1, d2)
    good = flux > 0                            # zero não existe em escala log
    print(f"{tag} {d1}-{d2}: {good.sum()} pontos com fluxo > 0 de {flux.size}")

    ax.set_extent((-180, 180, -90, 90), crs=pc)
    sc = ax.scatter(lon[good], lat[good], c=flux[good], cmap=cmap,
                    norm=LogNorm(VMIN, VMAX), s=4, alpha=0.8, transform=pc,
                    rasterized=True)
    ax.coastlines(linewidth=1.3, color="black", zorder=5).set_path_effects(
        [pe.withStroke(linewidth=3, foreground="white")])
    line, = ax.plot(eq_lon, eq_lat, color="#0050d0", linewidth=3, zorder=6, transform=pc)

    gl = ax.gridlines(crs=pc, draw_labels=True, linewidth=1.2, color="gray",
                      alpha=0.5, linestyle="--",
                      xlocs=range(-180, 181, 60), ylocs=range(-90, 91, 30))
    gl.xformatter, gl.yformatter = LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    gl.xlabel_style = gl.ylabel_style = {"size": FS}
    gl.top_labels = False
    gl.left_labels, gl.right_labels = i == 0, i == 1

    ax.set_title(f"{tag} {d1}–{d2} {calendar.month_abbr[month]} {year}",
                 fontsize=FS_TITLE, loc="left", fontweight="bold")

cax = fig.add_axes([0.3, 0.15, 0.4, 0.03])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
cb.ax.tick_params(labelsize=FS)
cb.set_label(r"PROBA-V/EPT e$^-$ 500–600 keV flux "
             r"[MeV$^{-1}$ cm$^{-2}$ s$^{-1}$ sr$^{-1}$]", fontsize=FS)
fig.legend([line], [f"IGRF magnetic equator ({ALT_KM} km)"], loc="center left",
           bbox_to_anchor=(0.735, 0.165), fontsize=FS - 2, frameon=False)

FIG_PATH.mkdir(exist_ok=True)
stem = f"probav_map_500-600keV_{year}{month:02d}_panels_ab"
for ext in ("png", "pdf"):
    fig.savefig(FIG_PATH / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    print("salvo:", FIG_PATH / f"{stem}.{ext}")
plt.show()

# %%
