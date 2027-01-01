"""
Generate a PROBA-V satellite position file for CIMI simulations.

The PROBA-V EPT Level 1 data provide satellite position in spherical
geographic coordinates:

    Long : geographic longitude [degrees]
    Lat  : geographic latitude [degrees]
    Rad  : geocentric radial distance [km]

This script:

1. Reads PROBA-V EPT Level 1 data for a selected period.
2. Creates a datetime column.
3. Converts spherical geographic coordinates to Cartesian GEO coordinates.
4. Validates the GEO conversion.
5. Transforms GEO coordinates to Solar Magnetic (SM) coordinates using
   PySPEDAS.
6. Validates the GEO -> SM transformation.
7. Creates a position dataset with the format required by the CIMI
   position file.
8. Saves the complete position dataset as CSV.
9. Saves the position dataset as a CIMI-compatible .pos file.
10. Reads the generated .pos file again and validates its contents.

Final .pos format:

    yyyy ddd hh mm ss XGEO YGEO ZGEO XSM YSM ZSM

Coordinates are expressed in Earth radii (Re).
"""
#%%
# =============================================================================
# IMPORTS
# =============================================================================

import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timedelta

from pyspedas.cotrans_tools.cotrans import cotrans

from probav_download import get_file

#%%
# =============================================================================
# USER SETTINGS
# =============================================================================

# -------------------------------------------------------------------------
# Input directory
# -------------------------------------------------------------------------
# -------------------------------------------------------------------------
# Root directory containing all yearly/monthly PROBA-V folders.
#
# Expected structure:
#
# data/
#   probaV/
#       probaV2015/
#           probaV201506/
#           probaV201507/
#           ...
# -------------------------------------------------------------------------

DATA_DIR = Path(
    r"C:\Users\karen\Programas\particle_precipitation\data\probaV"
)


# -------------------------------------------------------------------------
# Output directory
# -------------------------------------------------------------------------

OUTPUT_DIR = Path(
    r"C:\Users\karen\Programas\particle_precipitation\data\probaV"
)


# -------------------------------------------------------------------------
# Period to be processed
#
# From 2015-06-21 00:00:00
# To   2015-06-30 23:59:59
# -------------------------------------------------------------------------

START_DATE = datetime(2015, 6, 20)

END_DATE = datetime(2015, 7, 6)

#%%
# -------------------------------------------------------------------------
# PROBA-V file format
# -------------------------------------------------------------------------

HEADER_LINES = 25


# -------------------------------------------------------------------------
# Earth radius
#
# Used to convert radial distance from km to Earth radii.
# -------------------------------------------------------------------------

RE_KM = 6371.2


# =============================================================================
# PROBA-V EPT DATA COLUMNS
# =============================================================================

COLUMNS = [

    'Y', 'M', 'D', 'H', 'MI', 'S', 'mS', 'AMJD', 'FLAG',

    # Electron flux
    'e-fl-00', 'e-fl-01', 'e-fl-02',
    'e-fl-03', 'e-fl-04', 'e-fl-05',

    # Proton flux
    'p-fl-00', 'p-fl-01', 'p-fl-02',
    'p-fl-03', 'p-fl-04', 'p-fl-05',
    'p-fl-06', 'p-fl-07', 'p-fl-08', 'p-fl-09',

    # Helium flux
    'He-fl-00', 'He-fl-01', 'He-fl-02',
    'He-fl-03', 'He-fl-04', 'He-fl-05',
    'He-fl-06', 'He-fl-07', 'He-fl-08', 'He-fl-09',

    # Differential electron flux
    'e-dfl-00', 'e-dfl-01', 'e-dfl-02',
    'e-dfl-03', 'e-dfl-04', 'e-dfl-05',

    # Differential proton flux
    'p-dfl-00', 'p-dfl-01', 'p-dfl-02',
    'p-dfl-03', 'p-dfl-04', 'p-dfl-05',
    'p-dfl-06', 'p-dfl-07', 'p-dfl-08', 'p-dfl-09',

    # Differential helium flux
    'He-dfl-00', 'He-dfl-01', 'He-dfl-02',
    'He-dfl-03', 'He-dfl-04', 'He-dfl-05',
    'He-dfl-06', 'He-dfl-07', 'He-dfl-08', 'He-dfl-09',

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

#%%
# =============================================================================
# FUNCTION 1: READ PROBA-V DATA
# =============================================================================

def read_proba_data(
    data_dir,
    start_date,
    end_date,
    columns,
    header_lines=25
):
    
    """
    Read and concatenate all PROBA-V EPT daily files within the selected
    period.

    Returns
    -------
    pandas.DataFrame
        Concatenated PROBA-V dataset with a datetime column.
    """

    data_frames = []

    current_date = start_date

    while current_date <= end_date:

        # ---------------------------------------------------------------------
        # Build file name
        # ---------------------------------------------------------------------

        # ---------------------------------------------------------------------
# Build folder and filename
# ---------------------------------------------------------------------

        year_folder = (
            f"probaV{current_date.year:04d}"
        )

        month_folder = (
            f"probaV"
            f"{current_date.year:04d}"
            f"{current_date.month:02d}"
        )

        file_name = (
            f"PROBAV_EPT_"
            f"{current_date.year:04d}"
            f"{current_date.month:02d}"
            f"{current_date.day:02d}"
            f"_L1d.dat"
        )

        file_path = (
            data_dir
            / year_folder
            / month_folder
            / file_name
        )

        # Not in DATA_DIR: look for the .dat.gz or download it from the ESA portal
        if not file_path.exists():
            file_path = get_file(current_date) or file_path

        print(f"Reading: {file_path}")

        # ---------------------------------------------------------------------
        # Check whether file exists
        # ---------------------------------------------------------------------

        if not file_path.exists():

            print(
                f"WARNING: File not found: {file_path}"
            )

            current_date += timedelta(days=1)

            continue

        # ---------------------------------------------------------------------
        # Read numerical data
        # ---------------------------------------------------------------------

        data = np.loadtxt(
            file_path,
            skiprows=header_lines
        )

        # ---------------------------------------------------------------------
        # Create DataFrame
        # ---------------------------------------------------------------------

        df = pd.DataFrame(
            data,
            columns=columns
        )

        # ---------------------------------------------------------------------
        # Create datetime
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

        # Add milliseconds
        df['datetime'] += pd.to_timedelta(
            df['mS'],
            unit='ms'
        )

        data_frames.append(df)

        # ---------------------------------------------------------------------
        # Move to next day
        # ---------------------------------------------------------------------

        current_date += timedelta(days=1)

    # -------------------------------------------------------------------------
    # Check whether any files were found
    # -------------------------------------------------------------------------

    if not data_frames:

        raise FileNotFoundError(
            "No PROBA-V data files were found for the selected period."
        )

    # -------------------------------------------------------------------------
    # Concatenate all daily files
    # -------------------------------------------------------------------------

    dados = pd.concat(
        data_frames,
        ignore_index=True
    )

    # -------------------------------------------------------------------------
    # Sort chronologically
    # -------------------------------------------------------------------------

    dados = (
        dados
        .sort_values('datetime')
        .reset_index(drop=True)
    )

    return dados

#%%
# =============================================================================
# FUNCTION 2: SPHERICAL GEO -> CARTESIAN GEO
# =============================================================================

def spherical_to_cartesian_geo(
    longitude_deg,
    latitude_deg,
    radius_km,
    earth_radius_km=6371.2
):
    """
    Convert spherical geographic coordinates to Cartesian GEO coordinates.

    Returns
    -------
    x_geo, y_geo, z_geo
        Cartesian GEO coordinates in Earth radii (Re).
    """

    # Convert degrees to radians
    longitude_rad = np.deg2rad(
        longitude_deg
    )

    latitude_rad = np.deg2rad(
        latitude_deg
    )

    # Convert km to Re
    radius_re = (
        radius_km
        / earth_radius_km
    )

    # Cartesian coordinates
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

    return (
        x_geo,
        y_geo,
        z_geo
    )

#%%
# =============================================================================
# FUNCTION 3: VALIDATE GEO CONVERSION
# =============================================================================

def validate_geo_conversion(
    df,
    earth_radius_km=6371.2
):
    """
    Validate the spherical -> Cartesian GEO conversion.

    Returns
    -------
    pandas.Series
        Difference between reconstructed and original radial distance.
    """

    # Reconstruct radial distance from Cartesian coordinates
    radius_reconstructed = np.sqrt(
        df['XGEO']**2
        + df['YGEO']**2
        + df['ZGEO']**2
    )

    # Original radial distance in Re
    radius_original = (
        df['Rad']
        / earth_radius_km
    )

    # Conversion error
    conversion_error = (
        radius_reconstructed
        - radius_original
    )

    return conversion_error

#%%
# =============================================================================
# FUNCTION 4: GEO -> SM
# =============================================================================

def geo_to_sm(df):
    """
    Transform Cartesian GEO coordinates into Solar Magnetic (SM)
    coordinates using PySPEDAS.

    The transformation is time-dependent.
    """

    # Convert datetime to Unix time in seconds
    times = (
        df['datetime']
        .astype('int64')
        .to_numpy()
        / 1e9
    )

    # Extract GEO coordinates
    pos_geo = df[
        [
            'XGEO',
            'YGEO',
            'ZGEO'
        ]
    ].to_numpy()

    # Perform GEO -> SM transformation
    pos_sm = cotrans(
        time_in=times,
        data_in=pos_geo,
        coord_in='geo',
        coord_out='sm'
    )

    # Add SM coordinates
    df['XSM'] = pos_sm[:, 0]
    df['YSM'] = pos_sm[:, 1]
    df['ZSM'] = pos_sm[:, 2]

    return df

#%%
# =============================================================================
# FUNCTION 5: VALIDATE GEO -> SM
# =============================================================================

def validate_geo_sm(df):
    """
    Validate the GEO -> SM transformation by comparing the radial distance
    in both coordinate systems.

    Returns
    -------
    tuple
        radius_geo, radius_sm, conversion_error
    """

    # Radial distance in GEO
    radius_geo = np.sqrt(
        df['XGEO']**2
        + df['YGEO']**2
        + df['ZGEO']**2
    )

    # Radial distance in SM
    radius_sm = np.sqrt(
        df['XSM']**2
        + df['YSM']**2
        + df['ZSM']**2
    )

    # Difference
    conversion_error = (
        radius_sm
        - radius_geo
    )

    return (
        radius_geo,
        radius_sm,
        conversion_error
    )

#%%
# =============================================================================
# FUNCTION 6: CREATE CIMI POSITION DATASET
# =============================================================================

def create_position_dataset(df):
    """
    Create the PROBA-V position dataset in the same structure as the
    Van Allen position files.

    Format:

        yyyy ddd hh mm ss XGEO YGEO ZGEO XSM YSM ZSM
    """

    position_proba = pd.DataFrame()

    # -------------------------------------------------------------------------
    # Time information
    # -------------------------------------------------------------------------

    position_proba['yyyy'] = (
        df['datetime']
        .dt.year
        .astype(int)
    )

    position_proba['ddd'] = (
        df['datetime']
        .dt.dayofyear
        .astype(int)
    )

    position_proba['hh'] = (
        df['datetime']
        .dt.hour
        .astype(int)
    )

    position_proba['mm'] = (
        df['datetime']
        .dt.minute
        .astype(int)
    )

    position_proba['ss'] = (
        df['datetime']
        .dt.second
        .astype(int)
    )

    # -------------------------------------------------------------------------
    # GEO coordinates
    # -------------------------------------------------------------------------

    position_proba['XGEO'] = df['XGEO']
    position_proba['YGEO'] = df['YGEO']
    position_proba['ZGEO'] = df['ZGEO']

    # -------------------------------------------------------------------------
    # SM coordinates
    # -------------------------------------------------------------------------

    position_proba['XSM'] = df['XSM']
    position_proba['YSM'] = df['YSM']
    position_proba['ZSM'] = df['ZSM']

    return position_proba

#%%
# =============================================================================
# FUNCTION 7: SAVE CSV
# =============================================================================

def save_position_csv(
    position_proba,
    output_path
):
    """
    Save the complete PROBA-V position dataset as CSV.
    """

    position_proba.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nCSV file saved to:\n{output_path}"
    )

#%%
# =============================================================================
# FUNCTION 8: SAVE .POS FILE
# =============================================================================

def save_position_pos(
    position_proba,
    output_path
):
    """
    Save the PROBA-V position dataset in CIMI .pos format.

    Format:

        line 1: number of positions
        line 2: column names
        remaining lines: position data
    """

    number_of_positions = len(
        position_proba
    )

    # -------------------------------------------------------------------------
    # Header
    # -------------------------------------------------------------------------

    header_line_1 = (
        f"{number_of_positions:10d}"
        "        ; ipos, number of satellite positions"
    )

    header_line_2 = (
        "yyyy ddd hh mm ss  "
        "XGEO(re)  YGEO(re)  ZGEO(re)   "
        "XSM(re)   YSM(re)   ZSM(re)"
    )

    # -------------------------------------------------------------------------
    # Write file
    # -------------------------------------------------------------------------

    with open(
        output_path,
        'w'
    ) as file:

        file.write(
            header_line_1
            + "\n"
        )

        file.write(
            header_line_2
            + "\n"
        )

        # ---------------------------------------------------------------------
        # Write data
        # ---------------------------------------------------------------------

        for row in position_proba.itertuples(
            index=False
        ):

            file.write(
                f"{row.yyyy:4d} "
                f"{row.ddd:3d} "
                f"{row.hh:02d} "
                f"{row.mm:02d} "
                f"{row.ss:02d} "
                f"{row.XGEO:10.3f} "
                f"{row.YGEO:10.3f} "
                f"{row.ZGEO:10.3f} "
                f"{row.XSM:10.3f} "
                f"{row.YSM:10.3f} "
                f"{row.ZSM:10.3f}\n"
            )

    print(
        f"\n.POS file saved to:\n{output_path}"
    )

#%%
# =============================================================================
# FUNCTION 9: READ AND VALIDATE GENERATED .POS FILE
# =============================================================================

def read_and_validate_pos(
    pos_path
):
    """
    Read the generated .pos file and validate its structure.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing the position data read from the .pos file.
    """

    print("\n" + "=" * 70)
    print("VALIDATING GENERATED .POS FILE")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # Read all lines
    # -------------------------------------------------------------------------

    with open(
        pos_path,
        'r'
    ) as file:

        lines = file.readlines()

    # -------------------------------------------------------------------------
    # Read expected number of positions from first line
    # -------------------------------------------------------------------------

    expected_number = int(
        lines[0].split(';')[0].strip()
    )

    # -------------------------------------------------------------------------
    # Read position data
    # -------------------------------------------------------------------------

    pos_columns = [
        'yyyy',
        'ddd',
        'hh',
        'mm',
        'ss',
        'XGEO',
        'YGEO',
        'ZGEO',
        'XSM',
        'YSM',
        'ZSM'
    ]

    position_data = np.loadtxt(
        pos_path,
        skiprows=2
    )

    position_read = pd.DataFrame(
        position_data,
        columns=pos_columns
    )

    # -------------------------------------------------------------------------
    # Convert time columns to integers
    # -------------------------------------------------------------------------

    time_columns = [
        'yyyy',
        'ddd',
        'hh',
        'mm',
        'ss'
    ]

    position_read[
        time_columns
    ] = position_read[
        time_columns
    ].astype(int)

    # -------------------------------------------------------------------------
    # Validate number of records
    # -------------------------------------------------------------------------

    actual_number = len(
        position_read
    )

    print(
        f"\nNumber declared in .pos file: "
        f"{expected_number:,}"
    )

    print(
        f"Number of records actually read: "
        f"{actual_number:,}"
    )

    if expected_number == actual_number:

        print(
            "STATUS: Number of records is correct."
        )

    else:

        print(
            "WARNING: Number of records does not match."
        )

    # -------------------------------------------------------------------------
    # Display first records
    # -------------------------------------------------------------------------

    print(
        "\nFirst 10 records read from .pos:"
    )

    print(
        position_read
        .head(10)
        .to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # Display last records
    # -------------------------------------------------------------------------

    print(
        "\nLast 10 records read from .pos:"
    )

    print(
        position_read
        .tail(10)
        .to_string(index=False)
    )

    return position_read

#%%
# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    # =========================================================================
    # 1. READ PROBA-V DATA
    # =========================================================================

    print("\n" + "=" * 70)
    print("READING PROBA-V EPT DATA")
    print("=" * 70)

    dados = read_proba_data(
        data_dir=DATA_DIR,
        start_date=START_DATE,
        end_date=END_DATE,
        columns=COLUMNS,
        header_lines=HEADER_LINES
    )

    print(
        f"\nNumber of records: "
        f"{len(dados):,}"
    )

    print(
        f"\nTime interval:"
        f"\n  Start: {dados['datetime'].min()}"
        f"\n  End:   {dados['datetime'].max()}"
    )

    print(
        "\nNumber of records per day:"
    )

    print(
        dados
        .groupby(
            dados['datetime'].dt.date
        )
        .size()
    )

    # =========================================================================
    # 2. CONVERT SPHERICAL GEO -> CARTESIAN GEO
    # =========================================================================

    print("\n" + "=" * 70)
    print("CONVERTING SPHERICAL GEO -> CARTESIAN GEO")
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

    print(
        "\nGEO conversion completed."
    )


    # =========================================================================
    # 3. VALIDATE GEO CONVERSION
    # =========================================================================

    print("\n" + "=" * 70)
    print("VALIDATING GEO CONVERSION")
    print("=" * 70)

    geo_error = validate_geo_conversion(
        dados,
        earth_radius_km=RE_KM
    )

    print(
        "\nMaximum absolute GEO conversion error:"
    )

    print(
        f"{np.max(np.abs(geo_error)):.3e} Re"
    )


    # =========================================================================
    # 4. CONVERT GEO -> SM
    # =========================================================================

    print("\n" + "=" * 70)
    print("CONVERTING GEO -> SM")
    print("=" * 70)

    dados = geo_to_sm(
        dados
    )

    print(
        "\nGEO -> SM transformation completed."
    )


    # =========================================================================
    # 5. VALIDATE GEO -> SM
    # =========================================================================

    print("\n" + "=" * 70)
    print("VALIDATING GEO -> SM TRANSFORMATION")
    print("=" * 70)

    (
        radius_geo,
        radius_sm,
        sm_error
    ) = validate_geo_sm(
        dados
    )

    print(
        "\nMaximum absolute difference between "
        "GEO and SM radial distance:"
    )

    print(
        f"{np.max(np.abs(sm_error)):.3e} Re"
    )

    print(
        "\nMean absolute difference:"
    )

    print(
        f"{np.mean(np.abs(sm_error)):.3e} Re"
    )

    print(
        "\nMaximum radial distance in GEO:"
    )

    print(
        f"{radius_geo.max():.6f} Re"
    )

    print(
        "\nMaximum radial distance in SM:"
    )

    print(
        f"{radius_sm.max():.6f} Re"
    )


    # =========================================================================
    # 6. CREATE FINAL POSITION DATASET
    # =========================================================================

    print("\n" + "=" * 70)
    print("CREATING PROBA-V POSITION DATASET")
    print("=" * 70)

    position_proba = create_position_dataset(
        dados
    )

    print(
        "\nFirst 10 position records:"
    )

    print(
        position_proba
        .head(10)
        .to_string(index=False)
    )

    print(
        f"\nNumber of position records: "
        f"{len(position_proba):,}"
    )


    # =========================================================================
    # 7. CREATE OUTPUT DIRECTORY
    # =========================================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # =========================================================================
    # 8. SAVE CSV
    # =========================================================================

    period_string = (
    f"{START_DATE:%Y%m%d}_{END_DATE:%Y%m%d}"
    )

    csv_path = (
        OUTPUT_DIR
        / f"PROBAV_position_{period_string}.csv"
    )

    save_position_csv(
        position_proba,
        csv_path
    )


    # =========================================================================
    # 9. SAVE .POS
    # =========================================================================

    pos_path = (
    OUTPUT_DIR
    / f"PROBAV_position_{period_string}.pos"
    )

    save_position_pos(
        position_proba,
        pos_path
    )


    # =========================================================================
    # 10. READ AND VALIDATE GENERATED .POS
    # =========================================================================

    position_proba_read = (
        read_and_validate_pos(
            pos_path
        )
    )


    # =========================================================================
    # 11. FINAL SUMMARY
    # =========================================================================

    print("\n" + "=" * 70)
    print("PROCESSING COMPLETED")
    print("=" * 70)

    print(
        f"\nInput period:"
        f"\n  {START_DATE}"
        f"\n  to"
        f"\n  {END_DATE}"
    )

    print(
        f"\nNumber of position records: "
        f"{len(position_proba):,}"
    )

    print(
        f"\nCSV output:"
        f"\n  {csv_path}"
    )

    print(
        f"\n.POS output:"
        f"\n  {pos_path}"
    )

    print(
        "\nThe generated .pos file was successfully "
        "read and validated."
    )
# %%
