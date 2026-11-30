"""
Convert PROBA-V EPT geolocation data from spherical to Cartesian GEO coordinates.

The PROBA-V EPT Level 1 data provide the satellite position in spherical
geographic coordinates as:

    - Long : geographic longitude [degrees]
    - Lat  : geographic latitude [degrees]
    - Rad  : geocentric radial distance [km]

This script converts these coordinates into Cartesian Geocentric Equatorial
(GEO) coordinates:

    - XGEO
    - YGEO
    - ZGEO

The Cartesian coordinates are expressed in Earth radii (Re), using:

    Re = 6371.2 km

The resulting coordinates are intended to be used as the first step in
generating the PROBA-V satellite position file required for CIMI simulations.

The next step will be to transform the GEO coordinates into Solar Magnetic
(SM) coordinates:

    GEO -> SM

The SM coordinate transformation depends on time and on the orientation
of the Earth's magnetic dipole relative to the Sun.
"""

#%%
# =============================================================================
# IMPORTS
# =============================================================================

import numpy as np
import pandas as pd
from pathlib import Path
import pyspedas
from pyspedas.cotrans_tools.cotrans import cotrans

#%%
# =============================================================================
# USER SETTINGS
# =============================================================================

# Directory containing the PROBA-V EPT Level 1 daily files.
DATA_DIR = Path(

    r"C:\Users\karen\Programas\particle_precipitation\data\probaV"
)

# Period to be processed.
YEAR = 2015
MONTH = 6
DAY_START = 21
DAY_END = 24

# Number of header lines in the PROBA-V EPT files.
HEADER_LINES = 25

# Earth radius used to convert the radial distance from km to Re.
# The CIMI position file uses Earth radii as the distance unit.
RE_KM = 6371.2


# =============================================================================
# PROBA-V EPT DATA COLUMNS
# =============================================================================

# Column names of the PROBA-V EPT Level 1 data files.
COLUMNS = [
    'Y', 'M', 'D', 'H', 'MI', 'S', 'mS', 'AMJD', 'FLAG',

    # Electron flux
    'e-fl-00', 'e-fl-01', 'e-fl-02', 'e-fl-03',
    'e-fl-04', 'e-fl-05',

    # Proton flux
    'p-fl-00', 'p-fl-01', 'p-fl-02', 'p-fl-03',
    'p-fl-04', 'p-fl-05', 'p-fl-06', 'p-fl-07',
    'p-fl-08', 'p-fl-09',

    # Helium flux
    'He-fl-00', 'He-fl-01', 'He-fl-02', 'He-fl-03',
    'He-fl-04', 'He-fl-05', 'He-fl-06', 'He-fl-07',
    'He-fl-08', 'He-fl-09',

    # Differential electron flux
    'e-dfl-00', 'e-dfl-01', 'e-dfl-02', 'e-dfl-03',
    'e-dfl-04', 'e-dfl-05',

    # Differential proton flux
    'p-dfl-00', 'p-dfl-01', 'p-dfl-02', 'p-dfl-03',
    'p-dfl-04', 'p-dfl-05', 'p-dfl-06', 'p-dfl-07',
    'p-dfl-08', 'p-dfl-09',

    # Differential helium flux
    'He-dfl-00', 'He-dfl-01', 'He-dfl-02', 'He-dfl-03',
    'He-dfl-04', 'He-dfl-05', 'He-dfl-06', 'He-dfl-07',
    'He-dfl-08', 'He-dfl-09',

    # Quality and fitting parameters
    'e-Nit', 'p-Nit', 'He-Nit',
    'e-Chi2', 'p-Chi2', 'He-Chi2',

    # Magnetic field and position
    'Pitch',
    'B',
    'Bvec-0', 'Bvec-1', 'Bvec-2',
    'Long', 'Lat', 'Rad',

    # Additional magnetic coordinates
    'PitchU',
    'BvecU-0', 'BvecU-1', 'BvecU-2',
    'BU', 'LU', 'Rinv',
    'Lat_mag', 'Lat_inv', 'MLTU',

    # Invariant quantities
    'PitchI',
    'BvecI-0', 'BvecI-1', 'BvecI-2',
    'BI', 'LI', 'MLTI'
]


# =============================================================================
# FUNCTION: READ PROBA-V DATA
# =============================================================================

def read_proba_data(
    data_dir,
    year,
    month,
    day_start,
    day_end,
    columns,
    header_lines=25
):
    """
    Read and concatenate PROBA-V EPT daily data files.

    Parameters
    ----------
    data_dir : pathlib.Path
        Directory containing the PROBA-V EPT data files.

    year : int
        Year of the data.

    month : int
        Month of the data.

    day_start : int
        First day to be processed.

    day_end : int
        Last day to be processed.

    columns : list
        Names of the columns in the PROBA-V data files.

    header_lines : int
        Number of header lines to skip at the beginning of each file.

    Returns
    -------
    pandas.DataFrame
        Data from all selected days concatenated into a single DataFrame.
    """

    data_frames = []

    for day in range(day_start, day_end + 1):

        # Construct the file name.
        file_name = (
            f"PROBAV_EPT_{year:04d}{month:02d}{day:02d}_L1d.dat"
        )

        file_path = data_dir / file_name

        print(f"Reading: {file_path}")

        # Check whether the file exists before attempting to read it.
        if not file_path.exists():
            print(f"WARNING: File not found: {file_path}")
            continue

        # Read the numerical data.
        data = np.loadtxt(
            file_path,
            skiprows=header_lines
        )

        # Create a DataFrame using the predefined column names.
        df = pd.DataFrame(
            data,
            columns=columns
        )

        # ---------------------------------------------------------------------
        # Create a datetime column.
        #
        # The PROBA-V data provide the date and time in separate columns:
        #
        # Y, M, D, H, MI, S, mS
        #
        # The seconds column (S) and milliseconds column (mS) are combined
        # to obtain the complete timestamp.
        # ---------------------------------------------------------------------

        df['datetime'] = pd.to_datetime(
            {
                'year': df['Y'].astype(int),
                'month': df['M'].astype(int),
                'day': df['D'].astype(int),
                'hour': df['H'].astype(int),
                'minute': df['MI'].astype(int),
                'second': df['S'].astype(int)
            }
        )

        # Add milliseconds to the timestamp.
        df['datetime'] += pd.to_timedelta(
            df['mS'],
            unit='ms'
        )

        data_frames.append(df)

    # -------------------------------------------------------------------------
    # Concatenate all daily DataFrames.
    # -------------------------------------------------------------------------

    if not data_frames:
        raise FileNotFoundError(
            "No PROBA-V data files were found for the selected period."
        )

    dados = pd.concat(
        data_frames,
        ignore_index=True
    )

    # Sort data chronologically.
    dados = dados.sort_values(
        'datetime'
    ).reset_index(
        drop=True
    )

    return dados


# =============================================================================
# FUNCTION: CONVERT SPHERICAL GEO TO CARTESIAN GEO
# =============================================================================

def spherical_to_cartesian_geo(
    longitude_deg,
    latitude_deg,
    radius_km,
    earth_radius_km=6371.2
):
    """
    Convert spherical geographic coordinates to Cartesian GEO coordinates.

    Parameters
    ----------
    longitude_deg : array-like
        Geographic longitude in degrees.

    latitude_deg : array-like
        Geographic latitude in degrees.

    radius_km : array-like
        Geocentric radial distance in kilometers.

    earth_radius_km : float
        Earth radius in kilometers.

    Returns
    -------
    x_geo : pandas.Series or numpy.ndarray
        X coordinate in GEO, in Earth radii (Re).

    y_geo : pandas.Series or numpy.ndarray
        Y coordinate in GEO, in Earth radii (Re).

    z_geo : pandas.Series or numpy.ndarray
        Z coordinate in GEO, in Earth radii (Re).

    Notes
    -----
    The transformation is:

        X = r cos(latitude) cos(longitude)
        Y = r cos(latitude) sin(longitude)
        Z = r sin(latitude)

    where r is expressed in Earth radii.
    """

    # Convert longitude and latitude from degrees to radians.
    longitude_rad = np.deg2rad(longitude_deg)
    latitude_rad = np.deg2rad(latitude_deg)

    # Convert radial distance from kilometers to Earth radii.
    radius_re = radius_km / earth_radius_km

    # Calculate Cartesian GEO coordinates.
    x_geo = (
        radius_re
        * np.cos(latitude_rad)
        * np.cos(longitude_rad)
    )

    y_geo = (
        radius_re
        * np.cos(latitude_rad)
        * np.sin(longitude_rad)
    )

    z_geo = (
        radius_re
        * np.sin(latitude_rad)
    )

    return x_geo, y_geo, z_geo


# =============================================================================
# FUNCTION: CHECK GEO CONVERSION
# =============================================================================

def check_geo_conversion(
    df,
    earth_radius_km=6371.2
):
    """
    Check the consistency of the spherical-to-Cartesian GEO conversion.

    The radial distance reconstructed from the Cartesian coordinates should
    match the original radial distance provided by the PROBA-V data.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the original radial distance ('Rad') and the
        calculated Cartesian GEO coordinates ('XGEO', 'YGEO', 'ZGEO').

    earth_radius_km : float
        Earth radius in kilometers.

    Returns
    -------
    pandas.Series
        Difference between the reconstructed radius and the original radius,
        both expressed in Earth radii.
    """

    # Reconstruct the radial distance from the Cartesian coordinates.
    radius_reconstructed = np.sqrt(
        df['XGEO']**2
        + df['YGEO']**2
        + df['ZGEO']**2
    )

    # Convert the original radial distance from km to Re.
    radius_original = (
        df['Rad'] / earth_radius_km
    )

    # Calculate the conversion error.
    conversion_error = (
        radius_reconstructed
        - radius_original
    )

    return conversion_error


# =============================================================================
# MAIN SCRIPT
# =============================================================================

# Read the PROBA-V data.
dados = read_proba_data(
    data_dir=DATA_DIR,
    year=YEAR,
    month=MONTH,
    day_start=DAY_START,
    day_end=DAY_END,
    columns=COLUMNS,
    header_lines=HEADER_LINES
)


# =============================================================================
# DATASET SUMMARY
# =============================================================================

print("\n" + "=" * 70)
print("PROBA-V DATASET SUMMARY")
print("=" * 70)

print(f"\nNumber of records: {len(dados):,}")

print(
    f"\nTime interval:"
    f"\n  Start: {dados['datetime'].min()}"
    f"\n  End:   {dados['datetime'].max()}"
)

print("\nNumber of records per day:")

print(
    dados
    .groupby(dados['datetime'].dt.date)
    .size()
)


# =============================================================================
# POSITION DATA SUMMARY
# =============================================================================

print("\n" + "=" * 70)
print("PROBA-V POSITION DATA")
print("=" * 70)

print("\nStatistics of the original spherical coordinates:")

print(
    dados[
        ['Long', 'Lat', 'Rad']
    ].describe()
)

print("\nFirst 10 position records:")

print(
    dados[
        ['datetime', 'Long', 'Lat', 'Rad']
    ].head(10)
)


# =============================================================================
# CONVERT SPHERICAL COORDINATES TO CARTESIAN GEO
# =============================================================================

print("\n" + "=" * 70)
print("CONVERTING SPHERICAL GEO TO CARTESIAN GEO")
print("=" * 70)

(
    dados['XGEO'],
    dados['YGEO'],
    dados['ZGEO']
) = spherical_to_cartesian_geo(
    longitude_deg=dados['Long'],
    latitude_deg=dados['Lat'],
    radius_km=dados['Rad'],
    earth_radius_km=RE_KM
)


# =============================================================================
# VALIDATE GEO CONVERSION
# =============================================================================

# Calculate the difference between the original and reconstructed radius.
conversion_error = check_geo_conversion(
    dados,
    earth_radius_km=RE_KM
)

print("\nFirst 10 GEO positions:")

print(
    dados[
        [
            'datetime',
            'Long',
            'Lat',
            'Rad',
            'XGEO',
            'YGEO',
            'ZGEO'
        ]
    ].head(10)
)


print("\nStatistics of the Cartesian GEO coordinates:")

print(
    dados[
        ['XGEO', 'YGEO', 'ZGEO']
    ].describe()
)


print("\nMaximum absolute conversion error:")

print(
    f"{np.max(np.abs(conversion_error)):.3e} Re"
)


# =============================================================================
# NEXT STEP: GEO -> SM
# =============================================================================

# The next step is to transform the Cartesian GEO coordinates into
# Solar Magnetic (SM) coordinates.
#
# This transformation depends on the observation time and on the orientation
# of the Earth's magnetic dipole relative to the Sun.
#
# The resulting columns will be:
#
#     XSM
#     YSM
#     ZSM
#
# These coordinates will later be combined with:
#
#     datetime
#     XGEO
#     YGEO
#     ZGEO
#     XSM
#     YSM
#     ZSM
#
# to generate the PROBA-V position file required by CIMI.


# %%

# =============================================================================
# FUNCTION: CONVERT GEO TO SM
# =============================================================================

def geo_to_sm(
    df
):
    """
    Transform Cartesian GEO coordinates into Solar Magnetic (SM) coordinates.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the following columns:

            - datetime
            - XGEO
            - YGEO
            - ZGEO

    Returns
    -------
    pandas.DataFrame
        The input DataFrame with three additional columns:

            - XSM
            - YSM
            - ZSM

    Notes
    -----
    The GEO -> SM transformation is time-dependent.

    Therefore, the datetime associated with each satellite position is used
    in the coordinate transformation.
    """

    # -------------------------------------------------------------------------
    # Convert datetime to Unix time.
    #
    # PySPEDAS uses Unix timestamps in seconds.
    # -------------------------------------------------------------------------

    times = (
        df['datetime']
        .astype('int64')
        / 1e9
    ).to_numpy()

    # -------------------------------------------------------------------------
    # Extract Cartesian GEO coordinates.
    #
    # The resulting array has the shape:
    #
    #     (number_of_records, 3)
    #
    # with columns:
    #
    #     XGEO, YGEO, ZGEO
    # -------------------------------------------------------------------------

    pos_geo = df[
        [
            'XGEO',
            'YGEO',
            'ZGEO'
        ]
    ].to_numpy()

    # -------------------------------------------------------------------------
    # Perform GEO -> SM transformation.
    # -------------------------------------------------------------------------

    pos_sm = cotrans(
        time_in=times,
        data_in=pos_geo,
        coord_in='geo',
        coord_out='sm'
    )

    # -------------------------------------------------------------------------
    # Add the transformed coordinates to the DataFrame.
    # -------------------------------------------------------------------------

    df['XSM'] = pos_sm[:, 0]
    df['YSM'] = pos_sm[:, 1]
    df['ZSM'] = pos_sm[:, 2]

    return df


# %%

# =============================================================================
# TEST GEO -> SM TRANSFORMATION
# =============================================================================

print("\n" + "=" * 70)
print("TESTING GEO -> SM TRANSFORMATION")
print("=" * 70)

# Use only the first 10 records for the initial test.
dados_test = dados.head(10).copy()

# Perform GEO -> SM transformation.
dados_test = geo_to_sm(
    dados_test
)

# Display the results.
print("\nGEO and SM coordinates:")

print(
    dados_test[
        [
            'datetime',
            'XGEO',
            'YGEO',
            'ZGEO',
            'XSM',
            'YSM',
            'ZSM'
        ]
    ].to_string(index=False)
)

# %%
# =============================================================================
# CONVERT GEO -> SM FOR THE COMPLETE DATASET
# =============================================================================

print("\n" + "=" * 70)
print("CONVERTING GEO -> SM")
print("=" * 70)

dados = geo_to_sm(
    dados
)

print("\nGEO -> SM transformation completed successfully.")


# =============================================================================
# DISPLAY GEO AND SM COORDINATES
# =============================================================================

print("\nFirst 10 GEO and SM positions:")

print(
    dados[
        [
            'datetime',
            'XGEO',
            'YGEO',
            'ZGEO',
            'XSM',
            'YSM',
            'ZSM'
        ]
    ].head(10).to_string(index=False)
)


# %%

# =============================================================================
# VALIDATE GEO -> SM TRANSFORMATION
# =============================================================================

print("\n" + "=" * 70)
print("VALIDATING GEO -> SM TRANSFORMATION")
print("=" * 70)


# -------------------------------------------------------------------------
# Calculate radial distance in GEO.
# -------------------------------------------------------------------------

radius_geo = np.sqrt(
    dados['XGEO']**2
    + dados['YGEO']**2
    + dados['ZGEO']**2
)


# -------------------------------------------------------------------------
# Calculate radial distance in SM.
# -------------------------------------------------------------------------

radius_sm = np.sqrt(
    dados['XSM']**2
    + dados['YSM']**2
    + dados['ZSM']**2
)


# -------------------------------------------------------------------------
# Calculate the difference between the two radial distances.
# -------------------------------------------------------------------------

sm_conversion_error = (
    radius_sm
    - radius_geo
)


# -------------------------------------------------------------------------
# Print validation results.
# -------------------------------------------------------------------------

print("\nMaximum absolute difference between GEO and SM radial distance:")

print(
    f"{np.max(np.abs(sm_conversion_error)):.3e} Re"
)


print("\nMean absolute difference:")

print(
    f"{np.mean(np.abs(sm_conversion_error)):.3e} Re"
)


print("\nMaximum radial distance in GEO:")

print(
    f"{radius_geo.max():.6f} Re"
)


print("\nMaximum radial distance in SM:")

print(
    f"{radius_sm.max():.6f} Re"
)

#%%

# =============================================================================
# CREATE PROBA-V POSITION DATASET
# =============================================================================

position_proba = pd.DataFrame()

# Time information
position_proba['yyyy'] = dados['datetime'].dt.year
position_proba['ddd'] = dados['datetime'].dt.dayofyear
position_proba['hh'] = dados['datetime'].dt.hour
position_proba['mm'] = dados['datetime'].dt.minute
position_proba['ss'] = dados['datetime'].dt.second

# GEO coordinates
position_proba['XGEO'] = dados['XGEO']
position_proba['YGEO'] = dados['YGEO']
position_proba['ZGEO'] = dados['ZGEO']

# SM coordinates
position_proba['XSM'] = dados['XSM']
position_proba['YSM'] = dados['YSM']
position_proba['ZSM'] = dados['ZSM']


# =============================================================================
# DISPLAY FINAL POSITION DATASET
# =============================================================================

print("\n" + "=" * 70)
print("PROBA-V POSITION DATASET")
print("=" * 70)

print(
    position_proba.head(10).to_string(index=False)
)

print("\nNumber of position records:")
print(len(position_proba))


# %%
