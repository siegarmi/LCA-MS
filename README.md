# LCA-MS (Life cycle assessment of meat substitutes)

This repository contains the code and required input data files for an automated calculation pipeline to:
- Parse ingredient lists of complex food items (currently applied to meat substitutes)
- Estimate ingredient supply chains based on trade and production data
- Calculate environmental impacts including contribution and uncertainty analysis

## Requirements

### Database access

- [ecoinvent](https://ecoinvent.org/) license (username & password)
- [Agrifootprint](https://blonksustainability.nl/agri-footprint) v6.3 database in a Simapro.csv format
- [FABIO](https://doi.org/10.1021/acs.est.9b03554) v.2 database; contact martin.bruckner@wu.ac.at for more information and access to the database

Without access to these databases, some parts of the code (value chain creation, LCA inventory construction) cannot be run.
However, intermediate and final results after every step are provided.

### Software requirements

- python >=3.12

### Operating system tested on

- Microsoft Windows 11

### Hardware requirements

- No special hardware required
- The code was tested on HP 11th Gen Intel(R) Core(TM) i7 @ 2.80GHz, 2803 Mhz, 4 Core(s)

## Install 



## Run



## Model dependencies

The model is based on the [Brightway 2](https://github.com/brightway-lca/brightway2) library.

The code for loading the agrifootprint database and regionalizing the databases is based on work of [Jing et al. (2024)](https://doi.org/10.1021/acs.est.4c03005).

The regionalizide impact assessment methods were implemented based on data from [Scherer et al. (2023)](https://doi.org/10.1021/acs.est.3c04191), [Boulay et al. (2018)](https://doi.org/10.1007/s11367-017-1333-8), and [Oberschelp et al. (2020)](https://dx.doi.org/10.1021/acs.est.0c05691).

Transport distances were estimated using data from the []() and []().
