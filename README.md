# LCA-MS (Life cycle assessment of meat substitutes)

This repository contains the code and required input data files for an automated calculation pipeline to:
- Parse ingredient lists of complex food items (currently applied to meat substitutes)
- Estimate ingredient supply chains based on trade and production data
- Calculate environmental impacts including contribution and uncertainty analysis
- Calculate product-level Nutri-Scores

The workflow, methods, and outputs of the code are described in more detail here: DOI: XXX

The code can be applied to other product data than the one provided in the "stubs" folder.
Depending on the input, minor updates to the input files might be required, e.g.:
- Adding missing entries to the name migration file
- Adding nutritional data for missing ingredients
- Adding origin specifications for missing ingredients
- Adding life cycle inventories for missing ingredients

## Requirements

### Database access

- [ecoinvent](https://ecoinvent.org/) license (username & password)
- [Agrifootprint](https://blonksustainability.nl/agri-footprint) v6.3 database in a Simapro.csv format
- [FABIO](https://doi.org/10.1021/acs.est.9b03554) v.2 database; contact martin.bruckner@wu.ac.at for more information and access to the database

Without access to these databases, some parts of the code (value chain creation, LCA inventory construction) cannot be run.
However, intermediate and final results after every step are provided on [Zenodo](https://doi.org/10.5281/zenodo.24998694).

### Software requirements

- python >=3.11.14

### Operating system tested on

- Microsoft Windows 11

### Hardware requirements

- No special hardware required
- The code was tested on HP 11th Gen Intel(R) Core(TM) i7 @ 2.80GHz, 2803 Mhz, 4 Core(s)

## Install 

Clone the repository. Run the following line from your terminal / command prompt:
```
git clone https://github.com/siegarmi/LCA-MS.git
```

Set up the two python environments "ingredients" and "lca_meat_substitutes" using the provided yaml files.
Run the following lines from your terminal / command prompt:

```
conda env create -f /path/to/folder/ingredients.yml
conda env create -f /path/to/folder/lca_meat_substitutes.yml
```
For faster calculations on Windows/Linux/Intel Macs, run additionally:
```
conda install -c conda-forge pypardiso
```

The download and installation time is in the order of minutes.

## Run

It is recommended to run the code from the provided jupyter notebooks in the following order:
1. ingredient_list_parsing.ipynb (Runtime ~3h on regular laptop)
2. value_chain_creation.ipynb (Runtime ~30min on regular laptop)
3. LCA.ipynb (Runtime 8-10h on regular laptop; mainly database setup and regionalization; running the LCAs takes ~20min)
4. nutri_score_calculation.ipynb (1 min)

Outputs will be stored in the "Outputs" folder.

Either run them in an integrated development environment such as vs code or launch a jupyter lab.
To run the first two notebooks, the jupyter lab should be launched from the "ingredients" environment:

```
conda activate ingredient_list_parsing
jupyter lab
```

To run the last two notebooks, the jupyter lab should be launched from the "lca_meat_substitutes" environment:

```
conda activate lca_meat_substitutes
jupyter lab
```

From the jupyter lab that opens in the web browser, navigate to the cloned repository and open the notebook. Run the cells step by step.

If access to the databases listed under the section [Database access](#database-access) is unavailable, only the first and last script can be run.
However, (intermediate) results can be found in the Expected Outputs folder and on [Zenodo](https://doi.org/10.5281/zenodo.24998694).

The data can be inspected using data_inspection.ipynb.

Note that due to floating-point differences between platforms and library versions, re-running the formulation estimation optimization can yield slightly different results; the Expected Outputs here and on [Zenodo](https://doi.org/10.5281/zenodo.24998694) correspond to the published results.

## Model dependencies

The model is based on the [Brightway 2](https://github.com/brightway-lca/brightway2) library.

The code for loading the agrifootprint database and regionalizing the databases is based on work of [Jing et al. (2024)](https://doi.org/10.1021/acs.est.4c03005).

The regionalizide impact assessment methods were implemented based on data from [Scherer et al. (2023)](https://doi.org/10.1021/acs.est.3c04191), [Boulay et al. (2018)](https://doi.org/10.1007/s11367-017-1333-8), and [Oberschelp et al. (2020)](https://dx.doi.org/10.1021/acs.est.0c05691).

Transport distances were estimated using data from the [CERDI seadistance database](https://zenodo.org/records/46822#.VvFcNWMvyjp) and the [CEPII GeoDist database](https://cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=6).

## Use of AI
Parts of this code (mainly uncertainty_utils.py, uncertainty_diagnostics.py, and inspect_npz.py) were written with the help of Claude, Opus 5.5. All code was reviewed and tested by the authors, who take responsibility for it.
