# %%
import logging
import numpy as np
import pandas as pd
import gzip
import cartopy.crs as ccrs
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import pyIGRF14 as pyIGRF


import matplotlib.pyplot as plt
#from mpl_toolkits.basemap import Basemap
from matplotlib.colors import LogNorm, LinearSegmentedColormap
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
import matplotlib.gridspec as gridspec


from idl_colorbars import *
import itertools
import matplotlib.patheffects as pe
from matplotlib.patheffects import Stroke, Normal

import cartopy.mpl.geoaxes

from pathlib import Path
import calendar
import sys

# ========================
# TAMANHO DAS FONTES (mude aqui para todos os plots)
# ========================
FS = 16        # números dos eixos, legendas, valores de MLT
FS_LABEL = 18  # nomes dos eixos e da colorbar
FS_TITLE = 20  # títulos

# o mapa é uma figura grande (14x14), então usa fontes maiores
FS_MAP = 22        # latitude/longitude e números da colorbar
FS_MAP_LABEL = 24  # nome da colorbar
FS_MAP_TITLE = 28  # título

plt.rcParams.update({
    'font.size': FS,
    'axes.labelsize': FS_LABEL,
    'axes.titlesize': FS_TITLE,
    'figure.titlesize': FS_TITLE,
    'xtick.labelsize': FS,
    'ytick.labelsize': FS,
    'legend.fontsize': FS,
    'legend.title_fontsize': FS,
})


# %%


def calculateMag(xspace, yspace, year, height):
    euator = np.zeros((len(xspace), 2))
    inclination = np.zeros((len(yspace), len(xspace)))
    magnt = np.zeros((len(yspace), len(xspace)))
    for x in range(len(xspace)):
        for y in range(len(yspace)):
            decl, inc, hMag, xMag, yMag, zMag, fMAg = pyIGRF.igrf_value(yspace[y], xspace[x], height, year)
            inclination[y,x] = inc
            magnt[y,x] = fMAg



    
    equator = []
    for ii in range(inclination.shape[1]):
        
        temp = inclination[:,ii]

        sts = np.where((temp > -1) & (temp < 1))
        # print(sts)

        idx = sts[0][np.argmin(abs(temp[sts]))]


        equator.append(yspace[idx])    

    return inclination, equator, magnt
def add_zebra_frame(ax, lw=2, crs="pcarree", zorder=None):

    ax.spines["geo"].set_visible(False)
    left, right, bot, top = ax.get_extent()
    
    # Alternate black and white line segments
    bws = itertools.cycle(["k", "white"])

    xticks = sorted([left, *ax.get_xticks(), right])
    xticks = np.unique(np.array(xticks))
    yticks = sorted([bot, *ax.get_yticks(), top])
    yticks = np.unique(np.array(yticks))
    for ticks, which in zip([xticks, yticks], ["lon", "lat"]):
        for idx, (start, end) in enumerate(zip(ticks, ticks[1:])):
            bw = next(bws)
            if which == "lon":
                xs = [[start, end], [start, end]]
                ys = [[bot, bot], [top, top]]
            else:
                xs = [[left, left], [right, right]]
                ys = [[start, end], [start, end]]

            # For first and lastlines, used the "projecting" effect
            capstyle = "butt" if idx not in (0, len(ticks) - 2) else "projecting"
            for (xx, yy) in zip(xs, ys):
                ax.plot(
                    xx,
                    yy,
                    color=bw,
                    linewidth=lw,
                    clip_on=False,
                    transform=crs,
                    zorder=zorder,
                    solid_capstyle=capstyle,
                    # Add a black border to accentuate white segments
                    path_effects=[
                        pe.Stroke(linewidth=lw + 1, foreground="black"),
                        pe.Normal(),
                    ],
                )


# xspace = np.arange(-180,181,0.5)
# yspace = np.arange(-90,91, 0.5)
# incl, euator, magnt = calculateMag(xspace, yspace, 2024., 100)
  # Print each line (or process it as needed)
# %%
storm_num = "storm201503"
# Caminhos de cada computador (Dell G15 = Windows, MacBook = macOS)
if sys.platform == "win32":
    PROJECT_DIR = Path("C:/Users/karen/Programas/particle_precipitation")
    PATH = PROJECT_DIR / "data" / "probaV"
    FIG_PATH = PROJECT_DIR / "figures"

    def ept_file(year, month, day):
        return (PATH / f"probaV{year:04d}" / f"probaV{year:04d}{month:02d}"
                / f"PROBAV_EPT_{year:04d}{month:02d}{day:02d}_L1d.dat")
else:
    PROJECT_DIR = Path("/Users/karen/Projects/particle_precipitation")
    PATH = PROJECT_DIR / "scripts" / "PROBAV_EPT"
    FIG_PATH = PROJECT_DIR / "scripts" / "figures"

    def ept_file(year, month, day):
        return (PATH / f"{year:04d}{month:02d}"
                / f"PROBAV_EPT_{year:04d}{month:02d}{day:02d}_L1d.dat.gz")

# Controle de qualidade dos elétrons: medidas com e-Chi2 >= E_CHI2_MAX (ajuste
# do espectro ruim) são descartadas nas séries temporais. None = sem corte.
E_CHI2_MAX = 10.0

year = 2015
month = 3


day1 = 11
day2 = 16
datas = []

columns = ['Y', 'M', 'D', 'H', 'MI', 'S', 'mS', 'AMJD', 'FLAG', 'e-fl-00', 'e-fl-01', 'e-fl-02', 'e-fl-03', 
 'e-fl-04', 'e-fl-05', 'p-fl-00', 'p-fl-01', 'p-fl-02', 'p-fl-03', 'p-fl-04', 'p-fl-05', 'p-fl-06', 
 'p-fl-07', 'p-fl-08', 'p-fl-09', 'He-fl-00', 'He-fl-01', 'He-fl-02', 'He-fl-03', 'He-fl-04', 
 'He-fl-05', 'He-fl-06', 'He-fl-07', 'He-fl-08', 'He-fl-09', 'e-dfl-00', 'e-dfl-01', 'e-dfl-02', 
 'e-dfl-03', 'e-dfl-04', 'e-dfl-05', 'p-dfl-00', 'p-dfl-01', 'p-dfl-02', 'p-dfl-03', 'p-dfl-04', 
 'p-dfl-05', 'p-dfl-06', 'p-dfl-07', 'p-dfl-08', 'p-dfl-09', 'He-dfl-00', 'He-dfl-01', 'He-dfl-02', 
 'He-dfl-03', 'He-dfl-04', 'He-dfl-05', 'He-dfl-06', 'He-dfl-07', 'He-dfl-08', 'He-dfl-09', 
 'e-Nit', 'p-Nit', 'He-Nit', 'e-Chi2', 'p-Chi2', 'He-Chi2', 'Pitch', 'B', 'Bvec-0', 'Bvec-1', 
 'Bvec-2', 'Long', 'Lat', 'Rad', 'PitchU', 'BvecU-0', 'BvecU-1', 'BvecU-2', 'BU', 'LU', 'Rinv', 
 'Lat_mag', 'Lat_inv', 'MLTU', 'PitchI', 'BvecI-0', 'BvecI-1', 'BvecI-2', 'BI', 'LI', 'MLTI']
for day in range(day1,day2+1):
    data_path = ept_file(year, month, day)
    data = np.loadtxt(data_path,skiprows=25)

    df = pd.DataFrame(data, columns=columns)

    df['datetime'] = pd.to_datetime(
        df[['Y', 'M', 'D', 'H', 'MI', 'S']].astype(int).astype(str).agg('-'.join, axis=1),
        format='%Y-%m-%d-%H-%M-%S'
    )
    df['datetime'] += pd.to_timedelta(df['mS'] / 1000, unit='s')


    datas.append(df)


#%%

dados = pd.concat(datas)

print("Shape do DataFrame:")
print(dados.shape)

print("\nColunas:")
print(dados.columns.tolist())

print("\nPrimeiras linhas:")
print(dados.head())

print("\nÚltimas linhas:")
print(dados.tail())

print("\nTipos das colunas:")
print(dados.dtypes)

print("\nValores NaN por coluna:")
print(dados.isna().sum())

print("\nIntervalo temporal:")
print(dados['datetime'].min(), "até", dados['datetime'].max())

print("\nRad:")
print(dados['Rad'].describe())
print(dados['Rad'].head())

print("\nEstatísticas de Long, Lat e Rad:")
print(dados[['Long', 'Lat', 'Rad']].describe())

print("\nPrimeiras 20 linhas de Long, Lat e Rad:")
print(dados[['Long', 'Lat', 'Rad']].head(20))

print("\nDatas presentes nos dados:")
print(dados['datetime'].dt.date.unique())

print("\nNúmero de registros por dia:")
print(dados.groupby(dados['datetime'].dt.date).size())

# mask = (dados['datetime'] > '2017-07-18 14:30:00') & (dados['datetime'] <= '2017-07-18 15:50:50')

# # mask = (dados['Lat'] <= 15) & (dados['Lat'] >= -60)
# dados = dados.loc[mask]
# # mask2 = (dados['Long'] >= -90) & (dados['Long'] <= -20)
# dados = dados.loc[mask2]

# Assuming your DataFrame is called df and it has 'e-fl-00', 'Long', and 'Lat' columns
longitudes = dados['Long']
latitudes = dados['Lat']
values = dados['e-fl-00'] #electron 500-600 keV
#values = dados['e-fl-01'] #electron 600-700 keV
#values = dados['e-fl-02'] #electron 700-800 keV
#values = dados['p-fl-00'] #proton 9.50 - 13 MeV


# plt.figure(figsize=(10,5))
# plt.plot(np.log(values))

# YlOrRd sem o trecho mais claro (some no fundo branco); acessível para daltônicos
mycmap = LinearSegmentedColormap.from_list(
    "YlOrRd_cut", plt.get_cmap("YlOrRd")(np.linspace(0.1, 1, 256)))
# mycmap=getcmap(13)

# Set up the map
fig = plt.figure(figsize=(14, 14), dpi=200)

# crs = ccrs.Orthographic(central_longitude=-45, central_latitude=-5)
crs = ccrs.PlateCarree(central_longitude=0)

fig = plt.figure(figsize=(14, 14))
ax = fig.add_subplot(projection=crs)

# continentes por cima dos dados, com borda branca
ax.coastlines(linewidth=1.3, color="black", zorder=5).set_path_effects(
    [pe.withStroke(linewidth=3, foreground="white")])
ax.set_extent((-180, 180, -90, 90))
# ax.set_xticks((-180, -180, -90, -90))
# ax.set_yticks((25, 30, 35, 40))

add_zebra_frame(ax, crs=crs)

gl = ax.gridlines(crs=crs, draw_labels=True,
                  linewidth=2, color='gray', alpha=0.5, linestyle='--')

gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlabel_style = {'size': FS_MAP}
gl.ylabel_style = {'size': FS_MAP}

# ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)

# ax.clabel(CS, inline=True, fontsize=10)#, manual=manual_locations)
# ax.scatter(all_stations["GLongg"].values, all_stations["GLAT"].values, c="red")

# Scatter plot of the data
sc = ax.scatter(longitudes, latitudes, c=values, 
                cmap=mycmap, norm=LogNorm(vmin=1e0, vmax=1e7), s=4, alpha=0.8)

# Equador magnético (IGRF) na altitude da órbita do PROBA-V: só precisa da faixa de latitudes perto do equador,
# o que deixa o cálculo bem mais rápido do que a grade global
xspace = np.arange(-180, 181, 1.0)
yspace = np.arange(-30, 30.01, 0.25)
decimal_year = year + (month - 0.5) / 12
ALT_KM = 820  # altitude do PROBA-V [km]
incl, euator, magnt = calculateMag(xspace, yspace, decimal_year, ALT_KM)
ax.plot(xspace, euator, color="#0050d0", linewidth=3, zorder=6,
        label=f"IGRF magnetic equator ({ALT_KM} km)", transform=ccrs.PlateCarree())
# legenda fora do mapa (acima dos rótulos de longitude) para não cobrir os dados
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.07), fontsize=FS_MAP, frameon=False)

# CS = ax.contour(xspace, yspace,magnt, cmap='jet', transform=ccrs.PlateCarree())
# ax.clabel(CS, inline=True, fontsize=10)#, manual=manual_locations)
# # Add a colorbar
cbar = plt.colorbar(sc, pad=0.05, shrink=0.7, orientation='horizontal')
cbar.set_label(r'Electron flux [MeV$^{-1}$ cm$^{-2}$ s$^{-1}$ sr$^{-1}$]', fontsize=FS_MAP_LABEL)
cbar.ax.tick_params(labelsize=FS_MAP)

# Add a title
month_name = calendar.month_abbr[month]  # ex.: 6 -> "Jun"
ax.set_title(f"PROBA-V/EPT e$^-$ 500–600 keV, {day1}–{day2} {month_name} {year}\n",
             fontsize=FS_MAP_TITLE, pad=60)  # pad abre espaço para a legenda
#plt.title(f"700-800 keV, {day1:02d}-{day2:02d} {month}-{year} \n", fontsize=16)
#plt.title(f"9.50 - 13 MeV, {day1:02d}-{day2:02d} {month}-{year} \n", fontsize=16)


FIG_PATH.mkdir(exist_ok=True)  # garante que a pasta existe


#plt.savefig(f'{storm_num}_proba-v_500-600keV-{day1:02d}-{day2:02d}_{month}_{year}.jpg', dpi=200, bbox_inches='tight')

output_file = FIG_PATH / f"{storm_num}_proba-v_500-600keV-{day1:02d}-{day2:02d}_{month}_{year}.jpg"

plt.savefig(output_file, dpi=200, bbox_inches='tight')



# %% PLOTS SERIES TEMPORAIS
'''
quero plotar aqui as séries temporais de precipitação para cada canal
para isso, basta usar o dataframe "dados" e plotar a coluna "datetime" no eixo x
canais de energia: f"600-700 keV, f"700-800 keV 800-900 keV elétrons
f"9.50 - 13 MeV prótons

o problema é que esse fluxo está atrelado a uma latitude e a uma longitude, 
então preciso fazer um filtro para pegar os dados de uma região específica,
a região da SAMA

depois, preciso pegar o fluxo e transformar em uma série temporal 
para cada canal de energia.
'''

#Cria umfiltro espacial, pegando apenas os dados dentro da SAMA
mask_sama = (
    (dados['Lat'] >= -50) & (dados['Lat'] <= 0) &
    (dados['Long'] >= -90) & (dados['Long'] <= 40)
)

#Aplica o filtro e cria um novo dataframe só com os dados da SAMA
dados_sama = dados.loc[mask_sama].copy()
#define o índice temporal
dados_sama = dados_sama.set_index('datetime').sort_index()



# canais: 3 primeiros elétrons + 3 primeiros prótons
e_cols = ['e-fl-00', 'e-fl-01', 'e-fl-02']
p_cols = ['p-fl-00', 'p-fl-01', 'p-fl-02']

#zeros são medidas válidas (nenhuma partícula) e entram na média
#descarta apenas os elétrons com ajuste ruim do espectro
if E_CHI2_MAX is not None:
    dados_sama.loc[dados_sama['e-Chi2'] >= E_CHI2_MAX, e_cols] = np.nan

#as médias por minuto são aritméticas, ignorando os NaN
#agrupa os dados por minuto
resampled = dados_sama.resample('1min')

#cria um novo dataframe para armazenar as séries temporais
ts = pd.DataFrame()

# Para cada minuto:
# 1) pega todos os valores dentro da SAMA naquele minuto
# 2) calcula a média aritmética, incluindo os zeros
# 3) salva como um ponto da série temporal
# Representa o fluxo médio de partículas na SAMA em um intervalo de 1 minuto


# elétrons
ts['e_0'] = resampled['e-fl-00'].mean()
ts['e_1'] = resampled['e-fl-01'].mean()
ts['e_2'] = resampled['e-fl-02'].mean()

# prótons
ts['p_0'] = resampled['p-fl-00'].mean()
ts['p_1'] = resampled['p-fl-01'].mean()
ts['p_2'] = resampled['p-fl-02'].mean()

print(dados_sama['Lat'].min(), dados_sama['Lat'].max())
print(dados_sama['Long'].min(), dados_sama['Long'].max())

# ========================
# GRID + FIGURA
# ========================
fig = plt.figure(figsize=(12, 8))

gs = gridspec.GridSpec(
    2, 2,
    height_ratios=[1, 1],
    width_ratios=[8, 0.8],
    hspace=0.2,
    wspace=0.03
)

# ===================== AXES =====================
ax1 = fig.add_subplot(gs[0, 0])             # elétrons
ax2 = fig.add_subplot(gs[1, 0], sharex=ax1) # prótons

# Colunas da direita para legendas
ax1_leg = fig.add_subplot(gs[0, 1])
ax2_leg = fig.add_subplot(gs[1, 1])

for ax in [ax1_leg, ax2_leg]:
    ax.axis("off")

electron_labels = {
    'e_0': '500–600 keV',
    'e_1': '600–700 keV',
    'e_2': '700–800 keV'
}

proton_labels = {
    'p_0': '9.5–13 MeV',
    'p_1': '13–29 MeV',
    'p_2': '29–61 MeV'
}

# ========================
# ELÉTRONS
# ========================
for col in ['e_0', 'e_1', 'e_2']:
    ax1.plot(
        ts.index, ts[col],
        linewidth=1.2,
        label=electron_labels[col]
    )

ax1.set_yscale('log', nonpositive='mask')
ax1.set_ylabel('e$^-$ flux\n' r'[$\mathrm{MeV^{-1}\,cm^{-2}\,s^{-1}\,sr^{-1}}$]')

ax1.grid(True, which='major', linestyle='-', alpha=0.3)

ax1_leg.legend(
    *ax1.get_legend_handles_labels(),
    loc="upper left",
    frameon=False
)

# ========================
# PRÓTONS
# ========================
for col in ['p_0', 'p_1', 'p_2']:
    ax2.plot(
        ts.index, ts[col],
        linewidth=1.2,
        label=proton_labels[col]
    )

ax2.set_yscale('log', nonpositive='mask')
ax2.set_ylabel('p$^+$ flux\n' r'[$\mathrm{MeV^{-1}\,cm^{-2}\,s^{-1}\,sr^{-1}}$]')
ax2.set_xlabel(f'Time ({year})')

ax2.grid(True, which='major', linestyle='-', alpha=0.3)

ax2_leg.legend(
    *ax2.get_legend_handles_labels(),
    loc="upper left",
    frameon=False
)

# ========================
# AJUSTES FINAIS
# ========================
plt.subplots_adjust(right=0.85)

# datas curtas no eixo x (ex.: 17 Mar), com no máximo ~8 marcas
day_step = max(1, int(np.ceil((day2 - day1 + 1) / 8)))
ax2.xaxis.set_major_locator(mdates.DayLocator(interval=day_step))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax1.tick_params(labelbottom=False)  # os dois painéis têm o mesmo eixo x
fig.align_ylabels([ax1, ax2])

FIG_PATH.mkdir(exist_ok=True)

output_file = FIG_PATH / f"{storm_num}_proba-v_timeseries-{day1:02d}-{day2:02d}_{month}_{year}.jpg"

plt.savefig(output_file, dpi=200, bbox_inches='tight')

plt.show()



#%% checagem de dados disponíveis para um período específico


start_time = pd.Timestamp(2015, 6, 22, 8, 0, 0)
end_time   = pd.Timestamp(2015, 6, 22, 18, 0, 0)

dados_teste = dados_sama.loc[start_time:end_time]

print(dados_teste.index.min(), dados_teste.index.max())
print("Número de pontos:", len(dados_teste))



# %% PLOTS SERIES TEMPORAIS
'''
Séries temporais de precipitação na SAMA
com filtro temporal específico
'''

# ========================
# 1. FILTRO ESPACIAL (SAMA)
# ========================
mask_sama = (
    (dados['Lat'] >= -50) & (dados['Lat'] <= 0) &
    (dados['Long'] >= -90) & (dados['Long'] <= 40)
)

dados_sama = dados.loc[mask_sama].copy()

# ========================
# 2. ÍNDICE TEMPORAL
# ========================
dados_sama = dados_sama.set_index('datetime').sort_index()

# ========================
# 3. LIMPEZA
# ========================
e_cols = ['e-fl-00', 'e-fl-01', 'e-fl-02']
p_cols = ['p-fl-00', 'p-fl-01', 'p-fl-02']

if E_CHI2_MAX is not None:
    dados_sama.loc[dados_sama['e-Chi2'] >= E_CHI2_MAX, e_cols] = np.nan

# ========================
# 4. RESAMPLE (média aritmética, com os zeros)
# ========================
resampled = dados_sama.resample('1min')

ts = pd.DataFrame()

# elétrons
ts['e_0'] = resampled['e-fl-00'].mean()
ts['e_1'] = resampled['e-fl-01'].mean()
ts['e_2'] = resampled['e-fl-02'].mean()

# prótons
ts['p_0'] = resampled['p-fl-00'].mean()
ts['p_1'] = resampled['p-fl-01'].mean()
ts['p_2'] = resampled['p-fl-02'].mean()

# ========================
# 6. FILTRO TEMPORAL (PERÍODO 01)
# ========================
start_time = pd.to_datetime('2015-06-22 11:00:00')
end_time   = pd.to_datetime('2015-06-22 13:00:00')

#ts = ts.loc[start_time:end_time]
# cria grade temporal contínua
time_index = pd.date_range(start=start_time, end=end_time, freq='1min')
ts = ts.reindex(time_index)
print(ts.index.min(), ts.index.max())
print(len(ts))

# ========================
# 7. PLOT (GRIDSPEC)
# ========================

fig = plt.figure(figsize=(14, 8))

gs = gridspec.GridSpec(
    3, 2,
    height_ratios=[1, 1, 0.09],
    width_ratios=[8, 0.8],
    hspace=0.2,
    wspace=0.03
)


electron_labels = {
    'e_0': '0.5–0.6 MeV',
    'e_1': '0.6–0.7 MeV',
    'e_2': '0.7–0.8 MeV'
}

proton_labels = {
    'p_0': '9.5–13 MeV',
    'p_1': '13–29 MeV',
    'p_2': '29–61 MeV'
}


# ===================== AXES =====================
ax1 = fig.add_subplot(gs[0, 0])             # elétrons
ax2 = fig.add_subplot(gs[1, 0], sharex=ax1) # prótons
ax3 = fig.add_subplot(gs[2, 0], sharex=ax1) # MLTU

# Colunas da direita para legendas
ax1_leg = fig.add_subplot(gs[0, 1]) # leg elétrons
ax2_leg = fig.add_subplot(gs[1, 1]) # leg prótons
ax3_leg = fig.add_subplot(gs[2, 1]) # leg MLTU (vazio, só para manter o grid)
for ax in [ax1_leg, ax2_leg, ax3_leg]:
    ax.axis("off")




# ========================
# ELÉTRONS
# ========================
for col in ['e_0', 'e_1', 'e_2']:
    ax1.plot(
        ts.index, ts[col],
        marker='o', markersize=3,
        linewidth=1.2,
        label=electron_labels[col]
    )

ax1.set_yscale('log', nonpositive='mask')
ax1.set_ylabel('Electron flux\n'+r'[$\mathrm{MeV^{-1}\,cm^{-2}\,s^{-1}\,sr^{-1}}$]')
ax1.grid(True, which='major', axis='both', linestyle='-', linewidth=0.8, alpha=0.3)
ax1.grid(True, which='minor', axis='x', linestyle=':', linewidth=0.5, alpha=0.7)

ax1_leg.legend(
    *ax1.get_legend_handles_labels(),
    loc="upper left",
    fontsize=FS,
    frameon=False
)

# ========================
# PRÓTONS
# ========================
for col in ['p_0', 'p_1', 'p_2']:
    ax2.plot(
        ts.index, ts[col],
        marker='o', markersize=3,
        linewidth=1.2,
        label=proton_labels[col]
    )

ax2.set_yscale('log', nonpositive='mask')
ax2.set_ylabel('Proton flux\n'+r'[$\mathrm{MeV^{-1}\,cm^{-2}\,s^{-1}\,sr^{-1}}$]')
ax2.grid(True, which='major', axis='both', linestyle='-', linewidth=0.8, alpha=0.3)
ax2.grid(True, which='minor', axis='x', linestyle=':', linewidth=0.5, alpha=0.7)

ax2_leg.legend(
    *ax2.get_legend_handles_labels(),
    loc="upper left",
    fontsize=FS,
    frameon=False
)

# ========================
# EIXO X
# ========================

dt_hours = (end_time - start_time).total_seconds() / 3600

if dt_hours <= 3:
    major_locator = mdates.MinuteLocator(byminute=range(0, 60, 20))
    minor_locator = mdates.MinuteLocator(byminute=range(0, 60, 5))

elif dt_hours <= 48:
    major_locator = mdates.HourLocator(interval=3)
    minor_locator = mdates.HourLocator(interval=1)

else:
    major_locator = mdates.DayLocator()
    minor_locator = mdates.HourLocator(interval=6)


def format_ut_complex(x, pos):
    t = mdates.num2date(x).replace(tzinfo=None)
    if t.hour == 0 and t.minute == 0:
        return t.strftime("%H:%M\n%Y-%m-%d")
    return t.strftime("%H:%M")


# aplicar no eixo
ax2.xaxis.set_major_locator(major_locator)
ax2.xaxis.set_minor_locator(minor_locator)
ax2.xaxis.set_major_formatter(FuncFormatter(format_ut_complex))

ax2.set_xlim(start_time, end_time)
ax2.tick_params(axis='x', which='major', length=6)
ax2.tick_params(axis='x', which='minor', length=3)

# esconder labels nos outros painéis
for ax in [ax1, ax3]:
    ax.tick_params(labelbottom=False)

# alinhar labels
fig.align_ylabels([ax1, ax2, ax3])
for ax in [ax1, ax2, ax3]:
    ax.yaxis.label.set_size(FS_LABEL)

# ajuste de posição do ax3
pos = ax3.get_position()
ax3.set_position([pos.x0, pos.y0 - 0.04, pos.width, pos.height])

# ⚠️ IMPORTANTE: FORÇAR ATUALIZAÇÃO DOS TICKS AQUI (DEPOIS DE TUDO)
fig.canvas.draw()


# ========================
# MLTU
# ========================

ax3.set_ylabel("")
ax3.set_ylim(0, 24)
ax3.set_yticks([])
ax3.set_facecolor('none')

# sincronizar eixo X
ax3.set_xlim(ax2.get_xlim())

# remover bordas estilo Van Allen
for spine in ax3.spines.values():
    spine.set_visible(False)

ax3.tick_params(axis='x', which='both', length=0, labelbottom=False)
ticks = ax2.get_xticks()
t_marks = pd.to_datetime(mdates.num2date(ticks)).tz_localize(None)

# ========================
# MLTU NOS TICKS
# ========================
# medida mais próxima de cada tick, usando a órbita inteira (não só a SAMA)
mltu_orbita = dados.set_index('datetime')['MLTU'].sort_index()
mltu_marks = mltu_orbita.reindex(t_marks, method='nearest', tolerance=pd.Timedelta('1min')).values
# ========================
# PLOT ABAIXO DO EIXO X 
# ========================
for tt, m in zip(t_marks, mltu_marks):
    ax3.text(tt, 0.5, "–" if np.isnan(m) else f"{m:.1f}", ha="center", va="center", fontsize=FS, transform=ax3.get_xaxis_transform())

# label lateral
ax3.text(
    -0.05,
    0.5,
    "MLT",
    transform=ax3.transAxes,
    ha="right",
    va="center",
    fontsize=FS
)

# ========================
# AJUSTES FINAIS
# ========================
plt.subplots_adjust(right=0.85)

FIG_PATH.mkdir(exist_ok=True)

output_file = FIG_PATH / f"{storm_num}_proba-v_timeseries-zoom-{start_time:%Y%m%d_%H%M}-{end_time:%H%M}.jpg"

plt.savefig(output_file, dpi=200, bbox_inches='tight')

plt.show()
# %%



# %% PLOTS SERIES TEMPORAIS NOVA TENTATIVA
'''
Séries temporais de precipitação na SAMA
com filtro temporal específico
'''

# ========================
# 1. FILTRO ESPACIAL (SAMA)
# ========================
mask_sama = (
    (dados['Lat'] >= -50) & (dados['Lat'] <= 0) &
    (dados['Long'] >= -90) & (dados['Long'] <= 40)
)

dados_sama = dados.loc[mask_sama].copy()

# ========================
# 2. ÍNDICE TEMPORAL
# ========================
dados_sama = dados_sama.set_index('datetime').sort_index()

# ========================
# 3. LIMPEZA
# ========================
e_cols = ['e-fl-00', 'e-fl-01', 'e-fl-02']
p_cols = ['p-fl-00', 'p-fl-01', 'p-fl-02']

if E_CHI2_MAX is not None:
    dados_sama.loc[dados_sama['e-Chi2'] >= E_CHI2_MAX, e_cols] = np.nan

# ========================
# 4. RESAMPLE (média aritmética, com os zeros)
# ========================
resampled = dados_sama.resample('1min')

ts = pd.DataFrame()

# elétrons
ts['e_0'] = resampled['e-fl-00'].mean()
ts['e_1'] = resampled['e-fl-01'].mean()
ts['e_2'] = resampled['e-fl-02'].mean()

# prótons
ts['p_0'] = resampled['p-fl-00'].mean()
ts['p_1'] = resampled['p-fl-01'].mean()
ts['p_2'] = resampled['p-fl-02'].mean()

# ========================
# 6. FILTRO TEMPORAL (PERÍODO 02)
# ========================
start_time = pd.to_datetime('2015-06-23 3:00:00')
end_time   = pd.to_datetime('2015-06-23 8:00:00')

#ts = ts.loc[start_time:end_time]
# cria grade temporal contínua
time_index = pd.date_range(start=start_time, end=end_time, freq='1min')
ts = ts.reindex(time_index)
print(ts.index.min(), ts.index.max())
print(len(ts))

# ========================
# 7. PLOT (GRIDSPEC)
# ========================

fig = plt.figure(figsize=(14, 8))

gs = gridspec.GridSpec(
    2, 2,
    height_ratios=[1, 1],
    width_ratios=[8, 0.8],
    hspace=0.2,
    wspace=0.03
)


electron_labels = {
    'e_0': '0.5–0.6 MeV',
    'e_1': '0.6–0.7 MeV',
    'e_2': '0.7–0.8 MeV'
}

proton_labels = {
    'p_0': '9.5–13 MeV',
    'p_1': '13–29 MeV',
    'p_2': '29–61 MeV'
}


# ===================== AXES =====================
ax1 = fig.add_subplot(gs[0, 0])             # elétrons
ax2 = fig.add_subplot(gs[1, 0], sharex=ax1) # prótons


# Colunas da direita para legendas
ax1_leg = fig.add_subplot(gs[0, 1]) # leg elétrons
ax2_leg = fig.add_subplot(gs[1, 1]) # leg prótons

for ax in [ax1_leg, ax2_leg]:
    ax.axis("off")

# ========================
# ELÉTRONS
# ========================
for col in ['e_0', 'e_1', 'e_2']:
    ax1.plot(
        ts.index, ts[col],
        marker='o', markersize=3,
        linewidth=1.2,
        label=electron_labels[col]
    )

ax1.set_yscale('log', nonpositive='mask')
ax1.set_ylabel('Electron flux\n'+r'[$\mathrm{MeV^{-1}\,cm^{-2}\,s^{-1}\,sr^{-1}}$]')
ax1.grid(True, which='major', axis='both', linestyle='-', linewidth=0.8, alpha=0.3)
ax1.grid(True, which='minor', axis='x', linestyle=':', linewidth=0.5, alpha=0.7)

ax1_leg.legend(
    *ax1.get_legend_handles_labels(),
    loc="upper left",
    fontsize=FS,
    frameon=False
)

# ========================
# PRÓTONS
# ========================
for col in ['p_0', 'p_1', 'p_2']:
    ax2.plot(
        ts.index, ts[col],
        marker='o', markersize=3,
        linewidth=1.2,
        label=proton_labels[col]
    )

ax2.set_yscale('log', nonpositive='mask')
ax2.set_ylabel('Proton flux\n'+r'[$\mathrm{MeV^{-1}\,cm^{-2}\,s^{-1}\,sr^{-1}}$]')
ax2.grid(True, which='major', axis='both', linestyle='-', linewidth=0.8, alpha=0.3)
ax2.grid(True, which='minor', axis='x', linestyle=':', linewidth=0.5, alpha=0.7)

ax2_leg.legend(
    *ax2.get_legend_handles_labels(),
    loc="upper left",
    fontsize=FS,
    frameon=False
)



# eixo x: período inteiro pedido
ax2.set_xlim(start_time, end_time)
ax2.xaxis.set_major_locator(mdates.HourLocator())
ax2.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=range(0, 60, 15)))
ax2.xaxis.set_major_formatter(FuncFormatter(format_ut_complex))
ax2.set_xlabel(f"UT, {start_time:%Y-%m-%d}")
ax1.tick_params(labelbottom=False)

# alinhar labels
fig.align_ylabels([ax1, ax2])
for ax in [ax1, ax2]:
    ax.yaxis.label.set_size(FS_LABEL)


# ========================
# AJUSTES FINAIS
# ========================
plt.subplots_adjust(right=0.85)

FIG_PATH.mkdir(exist_ok=True)

output_file = FIG_PATH / f"{storm_num}_proba-v_timeseries-zoom-{start_time:%Y%m%d_%H%M}-{end_time:%H%M}.jpg"

plt.savefig(output_file, dpi=200, bbox_inches='tight')

plt.show()
# %%
