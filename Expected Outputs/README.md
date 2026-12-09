# Expected output files description

The archive pkl_and_npz_files.zip containing the Python pickle (.pkl) and NumPy (.npz) files can be accessed on [Zenodo](https://doi.org/10.5281/zenodo.24998694).

## Expected outputs after running ingredient_list_parsing.ipynb

### Unique_ingredients_base_level.csv

Contains a list of all unique ingredients found in the product sample.

### Optimization_output_summary.csv

Result summary of the first optimization step in the product formulation estimation. It shows the absolute and relative deviations of the estimated nutrient contents of the optimal solution against the nutrient contents declared on the product label. The last column additionally shows for which products no optimal solution could be found. These products (n = 14) had to be discarded for the rest of the analysis.

### Formulation_uncertainty_ingredient_ranges.csv

Shows for every ingredient in every product the optimal solution from the initial run, the final baseline solution kept for further assessments, as well as the min, max, mean, median, p5, and p95 of the sampling range. Ingredients are categorized as non-identifiable if the range of sampled contents is larger than 1g/100g or 25% of the sample mean to flag ingredients with a relatively large uncertainty. Range solves ok indicates whether the optimisation found a feasible minimum and maximum
for the ingredient (from at least one starting point each). If not, the reported range falls back to the most extreme feasible recipes found by sampling, so the true range (min - max) of feasible amounts may be wider than reported.

### Products_optimized_formulations.pkl

Stored product objects containing the baseline product formulations and the 100 sampled formulations.

## Expected outputs after running value_chain_creation.ipynb

### Products_supply_chains_{scenario}.pkl

Stored product objects where additionally the origin of every ingredient in the baseline formulation and the 100 sampled formulations is added according to the selected scenario. The scenarios are described in more detail in the linked publication.

## Expected outputs after running LCA.ipynb

### Products_term_tables_{scenario}.pkl

Stored product objects where additionally term tables are added. When the life cycle inventories (LCIs) of unit processes are linked to each product, the term tables keep track of the scaling factors of every unit process with respect to the final product (i.e., how much of unit process X is used by product Y, e.g., 1 kg of product Y requires 0.2 kg of wheat protein, and 13 tkm of cooled transport for distribution, etc.) This helps to speed up the following LCA calculations and contribution analysis significantly because equation system just needs to be solved once and results can then be scaled and added based on the links and scaling factors contained in the term tables.

### track_change_database_modifications.csv

A list of approximations used and modifications made to the life cycle inventories to represent georaphical locations as accurately as possible.

### Products_LCA_results_{impact assessment}_{scenario}.pkl

Stored product objects where additionally the LCA results for the baseline product formulation are stored. The impact assessment suffix (poore vs. regionalized) identifies whether the LCA results were calculated using the global impact assessment methods aligned with the paper from Poore & Nemecek (2018) or using the regionalized assessment methods.

### lca_recipe_samples_{impact assessment}_{scenario}.npz

Stored LCA results for each of the 100 sampled product formulations per product. The impact assessment suffix (poore vs. regionalized) identifies whether the LCA results were calculated using the global impact assessment methods aligned with the paper from Poore & Nemecek (2018) or using the regionalized assessment methods.

### LCA_results_summary_baseline.csv

Summary of the LCA results for the baseline product formulation under the baseline sourcing scenario. The results from the regionalized impact assessment methods are shown together with the results from the global impact assessment methods aligned with the paper from Poore & Nemecek (2018).

## Expected outputs after running nutri_score_calculation.ipynb

### Products_LCA_and_NutriScore_results_reginoalized_baseline.pkl

Stored product objects where additionally the NutriScores are added for the baseline product formulation and baseline sourcing scenario (NutriScores do not change with sourcing scenarios) using regionalized assessment methods.