# Particle Precipitation – PROBA-V EPT Analysis

## Description

This project processes Level 1d data from the PROBA-V EPT instrument 
(European Space Agency – SSA SWE portal) and generates global maps 
of energetic particle flux.

The script:

- Loads compressed `.dat.gz` EPT files
- Builds a pandas DataFrame with physical parameters
- Creates a datetime index
- Produces global geographic maps using Cartopy
- Plots electron flux (e-fl-00 channel: 500–600 keV)
- Applies logarithmic color normalization
- Saves high-resolution figures

## Data Source
European Space Agency (ESA) Space Weather Service – SWE portal
https://swe.ssa.esa.int/web/guest/csr-ept-federated

## Instrument
Data from the Energetic Particle Telescope (EPT) onboard PROBA-V.

## Dependencies

- numpy
- pandas
- matplotlib
- cartopy
- pyIGRF14
- gzip

Recommended environment creation:

conda create -n particle_precipitation python=3.11
conda activate particle_precipitation
conda install numpy pandas matplotlib cartopy
pip install pyIGRF14

## Directory Structure

particle_precipitation/
├── .vscode/
├── data/
├── scripts/
├── figures/
└── README.md

## Output

The script generates:

stormX_proba-v_500-600keV-DD-DD_MM_YYYY.jpg

High-resolution global maps (log-scale flux).

## Notes
- LogNorm is used with range 1e0 – 1e6.
- Magnetic field calculations (IGRF) are implemented but optional.
