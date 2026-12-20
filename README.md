<p align="center">
  <img src="RESCUES Horizontal Lockup@3x.png" alt="fig1" width="450px">
</p>

## Overview
**RESCUES** (**R**esilience **E**nhancement in **S**upply **C**hains **U**nder **E**nvironmental **S**hocks) is a dynamic economic network framework for assessing the direct and cascading economic impacts of individual and compound hydroclimatic shocks in agriculture.

This repository accompanies the manuscript *Global supply chains transmit and buffer hydroclimate shocks in agriculture*. The model builds on the 2016 Eora26 multi-regional input–output (MRIO) database, covering 189 countries and 26 sectors, and incorporates endogenous price adjustment, supplier reallocation, inventory buffering, overproduction, and production technology adjustment. The study considers 12 CMIP6 climate models, two Shared Socioeconomic Pathways (SSP1-2.6 and SSP5-8.5), and nine hydroclimatic shock categories (pluvial, drought, and compound events at extreme, severe, and moderate levels).

## Repository structure

| File or directory | Description |
|---|---|
| `simuPrice.py` | Main RESCUES simulation with endogenous price adjustment. |
| `simuPrice_ExpRes.py` | Simulates hydroclimatic shocks combined with agricultural export restrictions. |
| `UA_simuPrice.py` | Performs parameter uncertainty and sensitivity analysis. |
| `simuPrice_validation.py` | Historical case assessment based on the 2021 Henan floods in China. |
| `FUNC.py` | Auxiliary functions used in the RESCUES model. |
| `process_data.py` | MRIO data loading and preprocessing utilities. |
| `Eora26Structure.xlsx` | Eora26 regional and sectoral classification. |
| `World_Development_Indicators/` | Auxiliary socioeconomic and geographic data. |
| `LHS_sampling_price/` | Latin hypercube sampling scripts and experimental design. |
| `validation/` | Historical case assessment results. |
| `Plot_with_price/` | Plotting scripts, notebooks, and figure reproduction utilities. |


## Requirements

- Python 3.11 (simulation and post-processing), with NumPy, pandas, SciPy, and Jupyter Notebook.
- Additional visualization packages: Matplotlib, seaborn, GeoPandas, Cartopy, Pillow, generativepy, and joypy.
- R with `lhs` for Latin hypercube sampling. Circular trade-flow plots also require tidyverse, viridis, patchwork, hrbrthemes, circlize, chorddiag, and reticulate.

## Data availability

Due to file size constraints, the input datasets and simulation outputs are hosted separately on [Zenodo]([INSERT_ZENODO_DOI_LINK](https://doi.org/10.5281/zenodo.25408826)).

The Zenodo repository contains the following archives:

| Archive | Description |
|---|---|
| `pr.zip` | Processed precipitation and country-level SPI data. |
| `secondary_data.zip` | Processed agricultural production shocks and auxiliary input data. |
| `TechProExtreme.zip` | Hydroclimatic shock simulation results. |
| `TechProExpResExtreme.zip` | Export restriction simulation results. |
| `IOXExtreme.zip` | Production output results from parameter sensitivity analysis. |
| `E_VAExtreme.zip` | Value-added coefficients from parameter sensitivity analysis. |

The original 2016 Eora26 basic-price MRIO tables and associated labels can be obtained from the [Eora database](https://eora.org/).

Download and extract these archives into the root directory of the GitHub repository before running the model or reproducing the figures.

## Data Preparation

1. Clone or download this GitHub repository.
2. Download the four data archives from Zenodo.
3. Extract the archives into the root directory of the repository.
4. Check the directory structure and update local file paths in the simulation scripts and plotting notebooks as needed.

## Usage

Run the simulation scripts from the repository root. Before execution, update local input and output paths, create the required result directories, and check the selected SSP, climate model, and shock category. The scripts are configured for individual batches rather than all study scenarios in a single run.

1. **Prepare input data.** Place the 2016 Eora26 tables and labels in `Eora26_2016_bp/`, as expected by `process_data.py`. The processed agricultural shocks are provided in `secondary_data/ag_lossExtreme/`; the original gridded climate-data preprocessing is not included in this archive.

2. **Run the main simulation.** Execute `python simuPrice.py`. The model propagates agricultural production shocks through the global supply chain network over the study period (2016–2050), accounting for adaptive responses and price dynamics. Results are written to `Results_with_price/TechProExtreme/`, including annual output (`*_IOX.csv`), value-added coefficients (`*_E_VA.csv`), and direct damage (`*_DirectDamage.csv`). Order arrays are also used for trade-flow analysis; check the baseline order inputs and enable the relevant exports if needed.

3. **Run export restriction scenarios.** Execute `python simuPrice_ExpRes.py` to assess temporary 50% agricultural export restrictions imposed by the USA, China, India, and Indonesia, individually or jointly. Configure the SSP, shock severity, and two- or five-year restriction period beginning in 2025. Outputs are written to `Results_with_price/TechProExpResExtreme/`.

4. **Run uncertainty and sensitivity analysis.** Use `LHS_sampling_price/LHS_sampling.R` to generate the experimental design if needed, or use the supplied `exp_design_LHS.csv` after checking it against the parameter ranges in Supplementary Table S8. Execute `python UA_simuPrice.py` to run the baseline and 100 LHS parameter combinations varying 12 model parameters. Results are written to `Results_with_price/UA_TechPro/`.

5. **Run the historical case assessment.** Execute `python simuPrice_validation.py` to simulate economic impacts associated with the 2021 Henan floods. Selected outputs are provided in `validation/results_with_price/`.

6. **Reproduce figures.** Open the notebooks in `Plot_with_price/plot/` and execute the cells in order, or run the corresponding Python or R scripts. Adjust local data, figure, and font paths as necessary. Prepare aggregated order arrays with the `save_order_*.ipynb` notebooks for analyses that require bilateral trade flows. Some order-array exports in the simulation scripts are disabled by default.

## Figure reproduction

The following scripts generate the results and component panels used in the main and supplementary figures.

| Figure(s) | Plotting file(s) in `Plot_with_price/plot/` |
|---|---|
| Fig. 2; Fig. S1 | `Plot_IOV_Extreme.ipynb` |
| Fig. S2 | `plot_sector_combo.py` |
| Fig. 3; Fig. S3 | `Plot_per_event.ipynb`, `Plot_per_event_region.ipynb` |
| Fig. 4; Figs. S4–S8 | `Plot_dir_vs_ind_*.ipynb`, `Plot_ineq_gini.ipynb`, `Plot_ineq_ua_dir_vs_ind_*.ipynb` |
| Fig. 5; Figs. S9–S11 | `Plot_ExpRes_Extreme_tot.ipynb` (select shock severity) |
| Fig. 6a–f; Figs. S12–S15a–f | `Plot_ExpRes_all_sectors_*_5_country.ipynb` |
| Fig. 6g–i; Figs. S12–S15g–i | `Plot_ag_trade_loss_ExpRes_dev.R` |
| Figs. S16–S17 | `Plot_ExpRes_Combined_5_sectoral.ipynb` |
| Figs. S18–S22 | `Plot_ExpRes_ag_trade.ipynb` |
| Fig. S23 | `Plot_UA_price.ipynb` |

The figure directories under `Plot_with_price/` contain or receive outputs for the corresponding shock severities and export restriction scenarios. Geospatial plots require compatible Natural Earth boundary data.





