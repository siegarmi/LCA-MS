import pandas as pd
import numpy as np
from scipy.io import mmread
from collections import OrderedDict
import warnings

class CreateValueChains:

    def __init__(self):
        """
        Initialize the CreateValueChains class by loading necessary data files including the FABIO database.
        """

        self.final_demand_labels = pd.read_csv("Data/value_chain_creation/FABIO/fd_labels_new.csv")
        self.input_output_labels = pd.read_csv("Data/value_chain_creation/FABIO/io_labels_new.csv",sep=";")
        
        self.ingredient_origin_data = pd.read_csv("Data/value_chain_creation/Ingredient_origin_and_FABIO_classification.csv", sep=None, engine="python", encoding="utf-8-sig")

        self.total_output = pd.read_csv("Data/value_chain_creation/FABIO/X.csv")

        self.Y = {}
        self.L_value = {}
        self.environmental_extension = {}
        for year in [2015, 2016, 2017, 2020, 2021, 2022]:
            self.Y[f"{year}"] = mmread(f"Data/value_chain_creation/FABIO/Y_{year}.mtx").tocsr()
            self.L_value[f"{year}"] = mmread(f"Data/value_chain_creation/FABIO/L_value_{year}.mtx").tocsr()
            self.environmental_extension[f"{year}"] = pd.read_csv(f"Data/value_chain_creation/FABIO/E_{year}.csv")


    def run(self, product, use_producer_information, average_or_marginal, missing_ingredients_FABIO):
        """
        Execute the value chain creation process for a given ingredient to calculate ingredient amounts by origin.
        """

        self.get_production_location_and_ingredient_origin_specifications(product)
        self.calculate_ingredient_amounts_by_origin(product, use_producer_information, average_or_marginal, missing_ingredients_FABIO)
        self.calculate_reference_origin_split(product, use_producer_information, average_or_marginal)
        self.split_product_samples(product, main_attr="ingredient_amounts_by_origin", samples_attr="ingredients_quantified_uncertainty", out_attr="ingredients_quantified_uncertainty_origin")

    @staticmethod
    def round_sig(x, sig=3) -> float:
        """
        Round a number to a specified number of significant figures.
        """

        if np.isnan(x):
            return np.nan
        if x == 0:
            return 0

        return np.round(x, sig - int(np.floor(np.log10(abs(x)))) - 1)

    @staticmethod
    def get_production_location_and_ingredient_origin_specifications(product):
        """
        Retrieve the production location and ingredient origin specifications for a given product from the producer information dataset.
        """

        ingredient_origin_data = pd.read_csv("Data/value_chain_creation/Producer_information_ingredient_origin.csv", sep=None, engine="python", encoding="utf-8-sig")

        if product.brand.lower() not in ingredient_origin_data["Brand"].str.lower().values:
            print(product.brand)
        else:
            row = ingredient_origin_data.loc[ingredient_origin_data["Brand"].str.lower() == product.brand.lower()].squeeze()

        mapping = {
            "Production location": "location_production",
            "origin soy": "origin_soy_ingredients",
            "origin pea": "origin_pea_ingredients",
            "origin wheat": "origin_wheat_ingredients",
            "origin other ingredients": "origin_other_ingredients"
        }

        for col, attr in mapping.items():
            value = row[col]
            if pd.notna(value):
                setattr(product, attr, value)
    
    def calculate_ingredient_amounts_by_origin(self, product, use_producer_information, average_or_marginal,missing_ingredients_FABIO):
        """
        Calculate the amounts of each ingredient by origin for a given product.
        
        Parameters:
        - product: The product for which to calculate ingredient amounts by origin.
        - use_producer_information: Whether to prioritize specific origin information from producers (True/False).
        - average_or_marginal: Whether to use average market shares ("a") or marginal suppliers ("m") for ingredients covered by FABIO when producer information is not available.

        If selected, the algorithm prioritizes specific origin information from producers, then uses FABIO-based calculations for average market shares or marginal suppliers.
        If an ingredient is not covered by FABIO, the algorithm uses additional data proivded by other data sources.
        Finally, the algorithm defaults to the production country when no specific information is available.
        """

        for ingredient in product.ingredients_quantified:
            if ingredient[1] == 0:
                continue
            self.split_ingredient(ingredient, product, use_producer_information, average_or_marginal, missing_ingredients_FABIO)

    def split_ingredient(self, ingredient, product, use_producer_information, average_or_marginal, missing_ingredients_FABIO):
        """
        Split one ingredient (name, amount) by origin and append the result to product.ingredient_amounts_by_origin.
        """

        if ingredient[0].lower() not in self.ingredient_origin_data["name"].str.lower().values:
            missing_ingredients_FABIO.append(ingredient[0])
            product.ingredient_amounts_by_origin.append({
                "name": ingredient[0],
                "origin": product.location_production,
                "amount": self.round_sig(ingredient[1]),
                "specific_coverage": False
            })
        else:
            ingredient_origin_row = self.ingredient_origin_data.loc[self.ingredient_origin_data["name"].str.lower() == ingredient[0].lower()].squeeze()
            if pd.notna(ingredient_origin_row["specified_product_origin"]):
                if average_or_marginal == "a":
                    self.split_production(ingredient,product,ingredient_origin_row["specified_product_origin"])
                else:
                    self.get_main_supplier(ingredient,product,ingredient_origin_row["specified_product_origin"])
            elif ingredient_origin_row["covered_by_FABIO"] == "Yes":
                if use_producer_information == "y":
                    if "soy" in ingredient[0].lower() and product.origin_soy_ingredients:
                        self.split_production_equally(ingredient,product,average_or_marginal,product.origin_soy_ingredients,ingredient_origin_row)
                    elif "pea" in ingredient[0].lower() and "peanut" not in ingredient[0].lower() and "peach" not in ingredient[0].lower() and product.origin_pea_ingredients:
                        self.split_production_equally(ingredient,product,average_or_marginal,product.origin_pea_ingredients,ingredient_origin_row)
                    elif "wheat" in ingredient[0].lower() and product.origin_wheat_ingredients:
                        self.split_production_equally(ingredient,product,average_or_marginal,product.origin_wheat_ingredients,ingredient_origin_row)
                    elif product.origin_other_ingredients:
                        self.split_production_equally(ingredient,product,average_or_marginal,product.origin_other_ingredients,ingredient_origin_row)
                    elif average_or_marginal == "a":
                        self.get_average_market(ingredient,product,ingredient_origin_row,ingredient[1])
                    else:
                        self.get_marginal_supplier(ingredient,product,ingredient_origin_row,ingredient[1])
                elif average_or_marginal == "a":
                    self.get_average_market(ingredient,product,ingredient_origin_row,ingredient[1])
                else:
                    self.get_marginal_supplier(ingredient,product,ingredient_origin_row,ingredient[1])
            else:
                product.ingredient_amounts_by_origin.append({
                    "name": ingredient[0],
                    "origin": product.location_production,
                    "amount": self.round_sig(ingredient[1]),
                    "specific_coverage": True if ingredient_origin_row["specifically_covered"] == "yes" else False
                })

    def calculate_reference_origin_split(self, product, use_producer_information, average_or_marginal, reference_amount=1.0):
        """
        Origin split for ingredients that are 0 in the main solution (and therefore skipped there) but > 0 in some samples.
        The origin logic only produces relative shares (specified shares, equal split, average market shares or marginal supplier),
        so any positive reference amount gives the same split. The result is stored in
        product.ingredient_amounts_by_origin_reference and is NOT part of the main solution.
        """

        main = product.ingredient_amounts_by_origin
        samples = getattr(product, "ingredients_quantified_uncertainty", None)
        product.ingredient_amounts_by_origin_reference = []
        if not samples:
            return
        present = {e["name"] for e in main}
        needed = []
        for sample in samples:
            for name, qty in sample:
                if qty > 0 and name not in present and name not in needed:
                    needed.append(name)
        if not needed:
            return

        product.ingredient_amounts_by_origin = []          # temporary list, main solution is restored below
        try:
            for name in needed:
                self.split_ingredient((name, reference_amount), product, use_producer_information, average_or_marginal, [])
            product.ingredient_amounts_by_origin_reference = product.ingredient_amounts_by_origin
        finally:
            product.ingredient_amounts_by_origin = main

    def split_production(self, ingredient, product, ingredient_origin):
        """
        If multiple specific origins are provided for an ingredient, the ingredient amount is split by the provided shares.
        If shares are not provided, the ingredient amount is split equally.
        """

        countries_of_origin = ingredient_origin.split(",")
        if "(" in countries_of_origin[0]:
            for country in countries_of_origin:
                country_split = country.split(" (")
                country_name = country_split[0]
                amount = float(country_split[1].replace(")", ""))

                product.ingredient_amounts_by_origin.append({
                    "name": ingredient[0],
                    "origin": country_name.strip(),
                    "amount": self.round_sig(ingredient[1] * amount),
                    "specific_coverage": True
                })
        else:
            n_countries_of_origin = len(countries_of_origin)
            amount_per_country = ingredient[1] / n_countries_of_origin
            for country in countries_of_origin:
                product.ingredient_amounts_by_origin.append({
                        "name": ingredient[0],
                        "origin": country.strip(),
                        "amount": self.round_sig(amount_per_country),
                        "specific_coverage": True
                    })
                
    def get_main_supplier(self, ingredient, product, ingredient_origin):
        """
        If multiple specific origins are provided for an ingredient, the ingredient amount is assigned to the origin with the highest share.
        If shares are not provided, the first origin in the list is used.
        """

        countries_of_origin = ingredient_origin.split(",")
        if "(" in countries_of_origin[0]:
            max_share = 0
            main_supplier = None
            for country in countries_of_origin:
                country_split = country.split(" (")
                country_name = country_split[0]
                amount = float(country_split[1].replace(")", ""))
                if amount > max_share:
                    max_share = amount
                    main_supplier = country_name.strip()
            product.ingredient_amounts_by_origin.append({
                "name": ingredient[0],
                "origin": main_supplier,
                "amount": self.round_sig(ingredient[1]),
                "specific_coverage": True
            })
        else:
            product.ingredient_amounts_by_origin.append({
                "name": ingredient[0],
                "origin": countries_of_origin[0].strip(),
                "amount": self.round_sig(ingredient[1]),
                "specific_coverage": True
            })
    
    def split_production_equally(self, ingredient, product, average_or_marginal, ingredient_origin, ingredient_origin_row):
        """
        Splits the ingredient amount equally among the origins specified by producers.
        If Europe was defined as origin, the FABIO-based calculation for average market shares or marginal suppliers will be done only among European countries.
        """

        countries_of_origin = ingredient_origin.split(",")
        n_countries_of_origin = len(countries_of_origin)
        amount_per_country = ingredient[1] / n_countries_of_origin

        for country in countries_of_origin:
            if country.strip() == "EUR":
                if average_or_marginal == "a":
                    self.get_average_market(ingredient,product,ingredient_origin_row,amount_per_country,"EUR")
                else:
                    self.get_marginal_supplier(ingredient,product,ingredient_origin_row,amount_per_country,"EUR")
            else:
                product.ingredient_amounts_by_origin.append({
                    "name": ingredient[0],
                    "origin": country.strip(),
                    "amount": self.round_sig(amount_per_country),
                    "specific_coverage": True
                })
    
    def get_average_market(self, ingredient, product, ingredient_origin_row, total_amount : float = 1, region : str = None):
        """
        Calculate ingredient amounts by origin based on average market shares from FABIO for the years 2020-2022.
        
        Parameters:
        - total_amount: The total amount of the ingredient to be allocated by origin (default is 1, can be set to the actual amount of the ingredient in the product).
        - region: Optional parameter to specify a region (e.g., "EUR") to limit the FABIO-based calculation to that region. If None, global supply chains are considered.

        If the ingredient is an oil crop, the calculation is based on direct suppliers to food production in the target country.
        For other ingredients, the calculation traces flows back to primary producers contributing to food production in the target country.
        If no contributions are found for the ingredient in FABIO, the production country is used as origin.
        """

        FABIO_product_category = self.ingredient_origin_data.loc[
            self.ingredient_origin_data["name"].str.lower() == ingredient[0].lower(), 
            "name_in_FABIO"
        ].iloc[0]

        if "oil" in FABIO_product_category.lower() and "olive" not in FABIO_product_category.lower() and "other" not in FABIO_product_category.lower():
            contributions_2020 = self.get_direct_suppliers(ingredient, product.location_production, year=2020)
            contributions_2021 = self.get_direct_suppliers(ingredient, product.location_production, year=2021)
            contributions_2022 = self.get_direct_suppliers(ingredient, product.location_production, year=2022)
        else:
            contributions_2020 = self.get_primary_biomass_producers(ingredient, product.location_production, year=2020)
            contributions_2021 = self.get_primary_biomass_producers(ingredient, product.location_production, year=2021)
            contributions_2022 = self.get_primary_biomass_producers(ingredient, product.location_production, year=2022)
        contribution_list = [contributions_2020, contributions_2021, contributions_2022]
        contribution_list = [c for c in contribution_list if c is not None]

        if not contribution_list:
            print(f'\tNo contributions found for {ingredient[0]} in years 2020-2022. Production country {product.location_production} taken as origin.')
            product.ingredient_amounts_by_origin.append({
                "name": ingredient[0],
                "origin": product.location_production,
                "amount": self.round_sig(total_amount),
                "specific_coverage": False
            })
        else:
            #get contributors that together make up to threshold of total supply
            top_contributors = self.find_top_contributors(contribution_list, ingredient[0], region, threshold=0.8)
            for _, row in top_contributors.iterrows():
                product.ingredient_amounts_by_origin.append({
                    "name": ingredient[0],
                    "origin": row["ISO_3"],
                    "amount": self.round_sig(row["Relative_Share"] * total_amount),
                    "specific_coverage": True if ingredient_origin_row["specifically_covered"] == "yes" else False
                })

    def get_marginal_supplier(self, ingredient, product, ingredient_origin_row, total_amount = 1, region = None):
        """
        Identify the marginal supplier for an ingredient based on changes in contributions between the periods 2015-2017 and 2020-2022 in FABIO (marginal supplier = supplier whos contribution has increased the most).
        
        Parameters:
        - total_amount: The total amount of the ingredient to be allocated by origin (default is 1, can be set to the actual amount of the ingredient in the product).
        - region: Optional parameter to specify a region (e.g., "EUR") to limit the FABIO-based calculation to that region. If None, global supply chains are considered.

        If the ingredient is an oil crop, the calculation is based on direct suppliers to food production in the target country.
        For other ingredients, the calculation traces flows back to primary producers contributing to food production in the target country.
        If no contributions are found for the ingredient in FABIO, the production country is used as origin.
        """

        FABIO_product_category = self.ingredient_origin_data.loc[
            self.ingredient_origin_data["name"].str.lower() == ingredient[0].lower(), 
            "name_in_FABIO"
        ].iloc[0]

        if "oil" in FABIO_product_category.lower() and "olive" not in FABIO_product_category.lower() and "other" not in FABIO_product_category.lower():
            contributions_2015 = self.get_direct_suppliers(ingredient, product.location_production, year=2015)
            contributions_2016 = self.get_direct_suppliers(ingredient, product.location_production, year=2016)
            contributions_2017 = self.get_direct_suppliers(ingredient, product.location_production, year=2017)
            contributions_2020 = self.get_direct_suppliers(ingredient, product.location_production, year=2020)
            contributions_2021 = self.get_direct_suppliers(ingredient, product.location_production, year=2021)
            contributions_2022 = self.get_direct_suppliers(ingredient, product.location_production, year=2022)
        else:
            contributions_2015 = self.get_primary_biomass_producers(ingredient, product.location_production, year=2015)
            contributions_2016 = self.get_primary_biomass_producers(ingredient, product.location_production, year=2016)
            contributions_2017 = self.get_primary_biomass_producers(ingredient, product.location_production, year=2017)
            contributions_2020 = self.get_primary_biomass_producers(ingredient, product.location_production, year=2020)
            contributions_2021 = self.get_primary_biomass_producers(ingredient, product.location_production, year=2021)
            contributions_2022 = self.get_primary_biomass_producers(ingredient, product.location_production, year=2022)
        
        contribution_list_older = [contributions_2015, contributions_2016, contributions_2017]
        contribution_list_older = [c for c in contribution_list_older if c is not None]
        contribution_list_newer = [contributions_2020, contributions_2021, contributions_2022]
        contribution_list_newer = [c for c in contribution_list_newer if c is not None]

        if not contribution_list_older or not contribution_list_newer:
            print(f'\tNo contributions found for {ingredient[0]} in years 2020-2022 or 2015-2017. Production country {product.location_production} taken as origin.')
            product.ingredient_amounts_by_origin.append({
                "name": ingredient[0],
                "origin": product.location_production,
                "amount": self.round_sig(total_amount),
                "specific_coverage": False
            })
        else:
            marginal_supplier = self.find_marginal_contributor(contribution_list_older, contribution_list_newer, region)
            product.ingredient_amounts_by_origin.append({
                "name": ingredient[0],
                "origin": marginal_supplier["ISO_3"],
                "amount": self.round_sig(total_amount),
                "specific_coverage": True if ingredient_origin_row["specifically_covered"] == "yes" else False
            })

    def get_average_market_oilcrops(self, ingredient_name_lca, ingredient_name_fabio, location) -> list:
        """
        Calculate ingredient amounts by origin based on average market shares from FABIO for oil crops for the years 2020-2022.
        If no contributions are found for the ingredient in FABIO, the production country is used as origin.
        """
        
        ingredient_amounts_by_origin = []

        contributions_2020 = self.get_primary_biomass_producers(ingredient_name_fabio, location, year=2020, oilcrops=True)
        contributions_2021 = self.get_primary_biomass_producers(ingredient_name_fabio, location, year=2021, oilcrops=True)
        contributions_2022 = self.get_primary_biomass_producers(ingredient_name_fabio, location, year=2022, oilcrops=True)
        contribution_list = [contributions_2020, contributions_2021, contributions_2022]
        contribution_list = [c for c in contribution_list if c is not None]

        if not contribution_list:
            if ingredient_name_lca == "Coconuts, dehusked":
                print(f'\tNo contributions found for {ingredient_name_lca} in years 2020-2022. Using major producer Indonesia as origin.')
                ingredient_amounts_by_origin.append({
                    "name": ingredient_name_lca,
                    "origin": "IDN",
                    "amount": 1
                })
            else:
                print(f'\tNo contributions found for {ingredient_name_lca} in years 2020-2022. Production country {location} taken as origin.')
                ingredient_amounts_by_origin.append({
                    "name": ingredient_name_lca,
                    "origin": location,
                    "amount": 1
                })
        else:
            #get contributors that together make up to threshold of total supply
            top_contributors = self.find_top_contributors(contribution_list, ingredient_name_lca)
            for _, row in top_contributors.iterrows():
                ingredient_amounts_by_origin.append({
                    "name": ingredient_name_lca,
                    "origin": row["ISO_3"],
                    "amount": row["Relative_Share"]
                })
        
        return ingredient_amounts_by_origin

    def get_marginal_supplier_oilcrops(self, ingredient_name_lca, ingredient_name_fabio, location) -> list:
        """
        Identify the marginal supplier for an oil crop ingredient based on changes in contributions between the periods 2015-2017 and 2020-2022 in FABIO (marginal supplier = supplier whos contribution has increased the most).
        If no contributions are found for the ingredient in FABIO, the production country is used as origin.
        """

        ingredient_amounts_by_origin = []

        contributions_2015 = self.get_primary_biomass_producers(ingredient_name_fabio, location, year=2015, oilcrops=True)
        contributions_2016 = self.get_primary_biomass_producers(ingredient_name_fabio, location, year=2016, oilcrops=True)
        contributions_2017 = self.get_primary_biomass_producers(ingredient_name_fabio, location, year=2017, oilcrops=True)
        contributions_2020 = self.get_primary_biomass_producers(ingredient_name_fabio, location, year=2020, oilcrops=True)
        contributions_2021 = self.get_primary_biomass_producers(ingredient_name_fabio, location, year=2021, oilcrops=True)
        contributions_2022 = self.get_primary_biomass_producers(ingredient_name_fabio, location, year=2022, oilcrops=True)
        
        contribution_list_older = [contributions_2015, contributions_2016, contributions_2017]
        contribution_list_older = [c for c in contribution_list_older if c is not None]
        contribution_list_newer = [contributions_2020, contributions_2021, contributions_2022]
        contribution_list_newer = [c for c in contribution_list_newer if c is not None]

        if not contribution_list_older or not contribution_list_newer:
            print(f'\tNo contributions found for {ingredient_name_lca} in years 2020-2022 or 2015-2017. Production country {location} taken as origin.')
            ingredient_amounts_by_origin.append({
                "name": ingredient_name_lca,
                "origin": location,
                "amount": 1
            })
        else:
            marginal_supplier = self.find_marginal_contributor(contribution_list_older, contribution_list_newer)
            ingredient_amounts_by_origin.append({
                "name": ingredient_name_lca,
                "origin": marginal_supplier["ISO_3"],
                "amount": 1
            })

        return ingredient_amounts_by_origin

    def get_primary_biomass_producers(self, ingredient, location_production, year: int = 2022, oilcrops: bool = False) -> pd.DataFrame:
        """
        Calculates the contribution of production countries to the ingredient supply used for food applications in a given country and year using FABIO input-output data.
        """

        if oilcrops:
            FABIO_product_category = ingredient
        else:
            # Match FABIO nomenclature
            FABIO_product_category = self.ingredient_origin_data.loc[
                self.ingredient_origin_data["name"].str.lower() == ingredient[0].lower(), 
                "name_in_FABIO"
            ].iloc[0]

        # Get index for food utilization in target country
        index_final_demand = self.final_demand_labels[
            (self.final_demand_labels["iso3c"] == location_production) & 
            (self.final_demand_labels["fd"] == "food")
            ].index.tolist()[0]

        # Get indices for product group
        index_input_output = self.input_output_labels[
            (self.input_output_labels["item"].str.lower().str.contains(FABIO_product_category.lower(), regex=False))
        ].index.tolist()

        # Load Y matrix and build target demand vector
        Y = self.Y[f"{year}"]
        y_target = np.zeros((Y.shape[0], 1))
        for idx in index_input_output:
            y_target[idx, 0] = Y[idx, index_final_demand]

        # Load Leontief inverse and compute final demand
        L_value = self.L_value[f"{year}"]
        final_demand = L_value @ y_target

        # Load biomass extraction and total output for that year
        environmental_extension = self.environmental_extension[f"{year}"]
        primary_biomass_extraction = np.array(environmental_extension["biomass"])
        total_output_year = np.array(self.total_output[str(year)])

        #calculate biomass use by region to satisfy final demand in target country for food uses; calculate shares of each supply country
        biomass_intensity = np.divide(
            primary_biomass_extraction, 
            total_output_year, 
            out=np.zeros_like(primary_biomass_extraction), 
            where=total_output_year != 0
        ).reshape(-1, 1)

        biomass_use = biomass_intensity * final_demand

        n_regions = self.input_output_labels["iso3c"].nunique()
        n_sectors = int(biomass_use.size / n_regions)
        biomass_matrix = biomass_use.flatten().reshape((n_regions, n_sectors))

        biomass_by_region = biomass_matrix.sum(axis=1)
        total_biomass = biomass_by_region.sum()
        if total_biomass == 0:
            #print(ingredient[0])
            #print(FABIO_product_category)
            return None
        biomass_share = biomass_by_region / total_biomass

        # Prepare output dataframe
        iso3 = self.input_output_labels['iso3c'].unique().tolist()
        country_continent = self.input_output_labels[['area', 'continent']].drop_duplicates()

        contributions = pd.DataFrame({
            'ISO_3': iso3,
            'Region': country_continent['area'].tolist(),
            'Continent': country_continent['continent'].tolist(),
            'Biomass_Use': biomass_by_region,
            'Share': biomass_share
        })

        return contributions
    
    def get_direct_suppliers(self, ingredient, location_production, year=2022) -> pd.DataFrame:
        """
        Calculates the direct contribution of countries to the ingredient supply used for food applications in a given country and year using FABIO input-output data (relevant for oil crops).
        """

        # Match FABIO nomenclature
        FABIO_product_category = self.ingredient_origin_data.loc[
            self.ingredient_origin_data["name"].str.lower() == ingredient[0].lower(), 
            "name_in_FABIO"
        ].iloc[0]

        # Get index for food utilization in target country
        index_final_demand = self.final_demand_labels[
            (self.final_demand_labels["iso3c"] == location_production) & 
            (self.final_demand_labels["fd"] == "food")
            ].index.tolist()[0]

        # Get indices for product group (e.g. soybean oil sector)
        index_input_output = self.input_output_labels[
            (self.input_output_labels["item"].str.lower().str.contains(FABIO_product_category.lower(), regex=False))
        ].index.tolist()

        # Load Y matrix and extract *direct supplier contributions*
        Y = self.Y[f"{year}"]
        direct_suppliers = Y[index_input_output, index_final_demand]

        # ensure dense numpy array
        if hasattr(direct_suppliers, "toarray"):
            direct_suppliers = direct_suppliers.toarray().flatten()
        else:
            direct_suppliers = np.array(direct_suppliers).flatten()

        if direct_suppliers.sum() == 0:
            return None

        # Aggregate by region
        iso3 = self.input_output_labels.loc[index_input_output, "iso3c"].tolist()
        regions = self.input_output_labels.loc[index_input_output, "area"].tolist()
        continents = self.input_output_labels.loc[index_input_output, "continent"].tolist()

        contributions = pd.DataFrame({
            "ISO_3": iso3,
            "Region": regions,
            "Continent": continents,
            "Direct_Supply": direct_suppliers,
        })

        total = contributions["Direct_Supply"].sum()
        contributions["Share"] = contributions["Direct_Supply"] / total if total > 0 else 0

        return contributions

    @staticmethod
    def find_top_contributors(contribution_list, ingredient_name, region = None, threshold: float = 0.8) -> pd.DataFrame:
        """
        Identify the top contributing countries that together make up to a specified threshold of total supply for an ingredient based on average contributions across a defined time period.
        
        Parameters:
        - contribution_list: List of DataFrames containing contributions by country for multiple years.
        - ingredient_name: Name of the ingredient (used for logging purposes).
        - region: Optional parameter to specify a region (e.g., "EUR") to limit the selection to that region. If None, global supply chains are considered.
        - threshold: The cumulative share threshold to determine how many top contributors to select (default is 0.8 for 80%).
        """

        contributions = pd.concat(contribution_list, keys=range(len(contribution_list)))  # stacked with year index
        contributions = contributions.groupby(["ISO_3", "Region", "Continent"], as_index=False)["Share"].mean()
        contributions_all_countries = contributions.copy()
        #print("\n=== DEBUG RAW GROUPED CONTRIBUTIONS ===")
        #print(contributions_all_countries.sort_values("Share"))

        if region == "EUR":
            contributions = contributions[contributions['Continent'].isin(['EUR', 'EU'])]
        elif region:
            contributions = contributions[contributions['Continent'].isin(region)]
        contributions = contributions[contributions['Share'] > 0.05]

        if contributions.empty:
            print(f"No contributions above 0.05 share for {ingredient_name} in the specified continent. Global suppliers will be considered.")
            contributions = contributions_all_countries[contributions_all_countries['Share'] > 0.05]
            print(contributions)
        if contributions.empty:
            print(f"No contributions above 0.05 share globally for {ingredient_name}. All suppliers above 0.01 share will be considered.")
            contributions = contributions_all_countries[contributions_all_countries['Share'] > 0.01]
            print(contributions)

        contributions_sorted = contributions.sort_values("Share", ascending=False).reset_index(drop=True)
        # Cumulative sum to identify cutoff
        contributions_sorted["Cumulative_Share"] = contributions_sorted["Share"].cumsum()
        
        if contributions_sorted["Cumulative_Share"].max() >= threshold:
            # Find the index of the first row where cumulative share >= threshold
            cutoff_idx = (contributions_sorted["Cumulative_Share"] >= threshold).idxmax() + 1
            # Select all rows up to that index
            selected = contributions_sorted.iloc[:cutoff_idx].copy()
        else:
            selected = contributions_sorted.copy()

        # Normalize shares among selected countries
        total_selected_share = selected["Share"].sum()
        selected["Relative_Share"] = selected["Share"] / total_selected_share

        return selected.reset_index(drop=True)
    
    @classmethod
    def find_marginal_contributor(cls, contributions_period1, contributions_period2, region=None) -> pd.Series:
        """
        Identify the supplier with the largest increase in average contribution
        between two periods.
        
        Parameters:
        contributions_period1: list of DataFrames for earlier period (e.g., 2015-2017)
        contributions_period2: list of DataFrames for later period (e.g., 2020-2022)
        region: Optional parameter to specify a region (e.g., "EUR") to limit the selection to that region. If None, global supply chains are considered.
        """
        
        # Average shares for both periods
        avg1 = cls.average_shares(contributions_period1)
        avg2 = cls.average_shares(contributions_period2)

        # Merge on supplier (ISO_3 / Region / Continent)
        merged = pd.merge(avg1, avg2, on=["ISO_3", "Region", "Continent"], how="outer", suffixes=("_old", "_new")).fillna(0)

        # Compute change
        merged["Change"] = merged["Share_new"] - merged["Share_old"]

        # Optional: filter by region
        if region == "EUR":
            merged = merged[merged["Continent"].isin(["EUR", "EU"])]
        elif region:
            merged = merged[merged["Continent"].isin(region)]

        # Find the supplier with the largest increase
        marginal_supplier = merged.loc[merged["Change"].idxmax()]

        return marginal_supplier
    
    @staticmethod
    def average_shares(contributions_list) -> pd.DataFrame:
        """Compute average share per supplier across multiple years."""
        
        if isinstance(contributions_list, list):
            df = pd.concat(contributions_list, keys=range(len(contributions_list)))
            df_avg = df.groupby(["ISO_3", "Region", "Continent"], as_index=False)["Share"].mean()
        else:
            df_avg = contributions_list.copy()
        return df_avg
    
    #-------------------------------
    """
    Split the sampled recipes by supplying country, using the same origin shares as the main solution.

    main_split : list of dicts of the main (baseline) solution, e.g.
                {'name': 'soy protein concentrate', 'origin': 'UKR', 'amount': 0.0281, 'specific_coverage': True}
    samples    : product.ingredients_quantified_uncertainty = [[(name, quantity), ...], ...]

    For every ingredient the origin shares are taken from the main solution
    (share = amount of that origin / total amount of that ingredient in main_split)
    and applied to the quantity of that ingredient in each sample. All other keys of the
    dicts (e.g. 'specific_coverage') are copied unchanged. The split of every sample
    therefore sums to the sample's quantity for each ingredient.
    """
    @staticmethod
    def origin_shares(main_split):
        """{ingredient name: [(entry dict, share), ...]} with shares summing to 1 per ingredient."""
        groups = OrderedDict()
        for e in main_split:
            groups.setdefault(e["name"], []).append(e)
        shares = {}
        for name, entries in groups.items():
            total = sum(float(e["amount"]) for e in entries)
            if total > 0:
                shares[name] = [(e, float(e["amount"]) / total) for e in entries]
            else:  # all origins have zero amount: equal shares as a neutral fallback
                shares[name] = [(e, 1.0 / len(entries)) for e in entries]
        return shares

    @staticmethod
    def split_sample(sample, shares, missing):
        out = []
        for name, qty in sample:
            if name in shares:
                for e, s in shares[name]:
                    d = dict(e)                 # keeps origin, specific_coverage, ...
                    d["amount"] = float(qty) * s
                    out.append(d)
            else:                               # ingredient not in the main split: no origin information
                missing.add(name)
                out.append({"name": name, "origin": None, "amount": float(qty), "specific_coverage": False})
        return out

    def split_samples_by_origin(self,main_split, samples):
        """Returns a list (one entry per sample) of lists of dicts, same structure as main_split."""
        shares = self.origin_shares(main_split)
        missing = set()
        result = [self.split_sample(s, shares, missing) for s in samples]
        if missing:
            warnings.warn("No origin split in the main solution for: " + ", ".join(sorted(missing))
                        + " (kept with origin=None)")
        return result

    def split_product_samples(self,product,
                            main_attr="ingredients_quantified_origin",
                            samples_attr="ingredients_quantified_uncertainty",
                            out_attr="ingredients_quantified_uncertainty_origin"):
        """Reads the main split and the samples from the product object and stores the split samples on it.
        Change the attribute names to the ones you use."""
        main_split = getattr(product, main_attr)
        main_split = list(main_split or []) + list(getattr(product, main_attr + "_reference", None) or [])   # reference split for ingredients that are 0 in the main solution
        samples = getattr(product, samples_attr)
        if not main_split or not samples:
            return None
        setattr(product, out_attr, self.split_samples_by_origin(main_split, samples))
        return getattr(product, out_attr)