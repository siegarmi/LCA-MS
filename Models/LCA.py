import bw2data as bd
import bw2calc as bc
import numpy as np
from tqdm import tqdm
import pandas as pd
import bw2analyzer as bwa
import copy

class LCA:
    
    def __init__(self, methods: list[tuple], iterations: int = 10000, use_uncertainty: bool = False):
        """
        Initialize the LCA class.

        methods: list of impact assessment methods to apply (e.g., [("IPCC_AR6", "climate change", "GWP_100a"), ("ReCiPe Midpoint (H)", "climate change", "GWP 100a")])
        iterations: number of Monte Carlo iterations to perform
        use_uncertainty: whether to use uncertainty distributions in the LCA calculations (if False, will use deterministic values)
        """

        self.data_inventory = pd.read_csv("Data/life_cycle_inventory/inventory_additional_information.csv", sep=None, engine="python", skiprows=1, header=0, usecols=[0,1,4])
        self.countries_weighted_distances = pd.read_csv("Data/distances/dist_cepii.csv", sep=None, engine="python", usecols=[0,2,3,4,7],encoding="utf-8-sig")
        self.methods = methods
        self.results_overall = None
        self.results_overall_protein = None
        self.results_contribution = None
        self.results_contribution_protein = None
        self.iterations = iterations
        self.use_uncertainty = use_uncertainty
        self.demands = []

    def add_demand(self, activity, amount):
        """
        Add a demand to the LCA object.
        activity: a `bd.Node` object
        amount: the amount of the activity; i.e., the functional unit (e.g., 1 for 1 kg)
        """

        self.demands.append({activity: amount})
    
    def MultiLCA(self) -> dict[int : dict[tuple, list[float]]]:
        """
        If use_uncertainty = True: perform Monte Carlo LCA calculations for all added demands and specified methods.
        Else: perform deterministic LCA calculations for all added demands and specified methods.

        Returns a nested dictionary containing the results for each demand and method,
        where the keys of the outer dictionary are the demand names (e.g., "Product A, at retailer"),
        the keys of the inner dictionaries are the methods (e.g., ("IPCC_AR6", "climate change", "GWP_100a")),
        and the values are lists of results (one per Monte Carlo iteration, or a single value if use_uncertainty=False).
        """

        # Create all possible demands
        all_demands = {k: v for demand in self.demands for k, v in demand.items()}
        # Create a single LCA object and use uncertainty distributions
        if self.methods[0] in bd.methods:
            np.random.seed(42)
            lca = bc.LCA(demand=all_demands, method=self.methods[0], use_distributions=self.use_uncertainty, seed_override = 42)
            lca.lci()
        else:
            raise ValueError(f"{self.methods[0]} is not a defined impact assessment method. Please select an existing impact assessment method as the first element of the methods list.")

        # Create a list of characterization matrices
        C_matrices = {}

        for method in self.methods:
            if method in bd.methods:
                lca.switch_method(method)
                C_matrices[method] = lca.characterization_matrix.copy()
            else:
                raise ValueError(f"{method} is not a defined impact assessment method.")

        # Create container for results
        

        self.results_overall = {
            list(demand.keys())[0].get("name"): {method: [] for method in self.methods}
            for demand in self.demands
        }

        # Do monte carlo iterations for all functional units and impact categories
        print(f"Calculating results for {self.iterations} iterations.")
        for _ in tqdm(range(self.iterations), desc="Processing",unit="step"):
            # Resample all matrices
            next(lca)
            for demand in self.demands:
                # Convert to integer ids instead of `bd.Node` objects
                lca.lci({key.id: value for key, value in demand.items()})
                demand_name = list(demand.keys())[0].get("name")
                for method in self.methods:
                    self.results_overall[demand_name][method].append(
                        (C_matrices[method] * lca.inventory).sum()
                    )
    
    def calculate_results_per_kg_protein(self, Products):
        """
        Convert the overall results per kg of product to per kg of protein by dividing by the protein content of each product.
        """        

        self.results_overall_protein = copy.deepcopy(self.results_overall)
        for idx, product in enumerate(Products):
            protein_content = product.protein
            for method, values in self.results_overall_protein[f'{product.name}, number {idx}, at retailer'].items():
                self.results_overall_protein[f'{product.name}, number {idx}, at retailer'][method] = [v / protein_content * 100 for v in values]
    
    def assign_summarized_results_to_products(self, Products):
        """
        Summarize the Monte Carlo results (e.g., mean, standard deviation, quantiles) for each product and assign them to the product's LCA_results attribute.
        """

        for idx, product in enumerate(Products):
            product.LCA_results["mass"] = self.summarize_mc_results(self.results_overall[f'{product.name}, number {idx}, at retailer'])
            product.LCA_results["protein"] = self.summarize_mc_results(self.results_overall_protein[f'{product.name}, number {idx}, at retailer'])

    def summarize_mc_results(self, mc_results: dict[str, list[float]]) -> pd.DataFrame:
        """
        Summarizes the Monte Carlo results for a given method by calculating statistics such as mean, standard deviation, and quantiles.
        If only one value is present (deterministic LCA), it will return that value.

        mc_results: dict[method -> list of Monte Carlo results]
        returns: DataFrame with methods as columns and stats as rows
        """
        stats = {}
          # example quantiles
        
        for method, values in mc_results.items():
            arr = np.array(values)
            if isinstance(method, tuple) and len(method) >= 3:
                if method[0] == 'IPCC_AR6' or method[0] == 'PM regionalized' or method[0] == 'AWARE regionalized' or method[0] == 'Biodiversity regionalized':
                    method_label = f"{method[1]} - {method[2]}"
                else:
                    method_label = method[2]
            else:
                method_label = method
            if len(arr) > 1:
                quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
                stats[method_label] = [
                    arr.mean(),
                    arr.std(),
                    *np.quantile(arr, quantiles)
                ]
            else:
                stats[method_label] = [arr[0]]
        
        if len(next(iter(mc_results.values()))) > 1:
            index = ["mean", "sd"] + [f"{int(q*100)}%" for q in quantiles]
        else:
            index = ["mean"]

        df = pd.DataFrame(stats, index=index)
        return df
    
    def ContributionAnalysis(self, Products):
        """
        Perform contribution analysis for each product and method, summarizing the contributions of different subprocesses (e.g., transport, packaging, manufacturing) to the overall impact.
        """


        self.results_contribution = {
            f'{list(demand.keys())[0].get("name")}, {list(demand.keys())[0].get("location")}': {method: [] for method in self.methods}
            for demand in self.demands
        }

        for idx, product in enumerate(tqdm(Products, desc="Processing",unit="step")):
            activity = list(self.demands[idx].keys())[0]
            product_string = f'{activity.get("name")}, {activity.get("location")}'

            biodiversity_method = False
            for method in self.methods:
                if "Biodiversity" in method[0]:
                    biodiversity_method = True

                ca = bwa.utils.recursive_calculation_to_object(
                    activity,
                    method,
                    amount=1,  # How much of the activity? (same as in our FU)
                    max_level=1,  # How many levels deep in the CA do you want to go?
                    cutoff=1e-50 # Cutoff for contribution (e.g., 0.01 = 1%)
                )
                product.LCA_results["CA_all_ingredients"][method] = []
                ca_summarized = self.summarize_contributions(ca, product, method)
                self.results_contribution[product_string][method].append(ca_summarized)
            if biodiversity_method:
                self.results_contribution[product_string][('Biodiversity regionalized', 'Total', 'Biodiversity loss (LUBL)')] = self.caculate_total_biodiversity_loss_results(product_string)

    def summarize_contributions(self, ca, product, method) -> pd.DataFrame:
        """
        ca: list of contribution dicts
        name_to_category: dict mapping process name -> category name

        Returns:
            filtered_ca: list with detailed entries replaced by category aggregates
        """
        processing_steps = [
            "freeze texturization",
            "moulding shapes",
            "moulding deli",
            "moulding sausages",
            "low moisture extrusion",
            "high moisture extrusion",
            "slicing of ingredients",
            "steam blanching",
            "water blanching",
            "steam peeling",
            "washing of ingredients"
        ]

        categories = self.data_inventory.copy()
        for activity_name in processing_steps:
            categories.loc[len(categories)] = [None, "Product manufacturing", activity_name]

        name_to_category = dict(zip(
            categories["activity_name"],
            categories["type"]
        ))

        # Step 1: aggregate values by category
        category_totals = {}
        aggregated_entries = set()
        
        for entry in ca:
            category = None
            name = entry["name"]

            if "transport" in name.lower():
                category = "Transport"
            elif "packaging" in name.lower():
                category = "Packaging"
            elif "at retailer" in name.lower():
                category = "Overall"
            elif name in name_to_category:
                category = name_to_category[name]
            else:
                print(f"Unmapped activity: {name}")

            # skip entries that have no category mapping
            if category is None:
                continue
            
            #safe the detailed results for all ingredients to use later for figures
            entry_copy = entry.copy()
            for k in ['label', 'parent', 'key']:
                entry_copy.pop(k, None)
            if category == "Functional ingredients":
                entry_copy["type"] = "functional"
            elif category == "Bulk ingredients":
                entry_copy["type"] = "bulk"
            product.LCA_results["CA_all_ingredients"][method].append(entry_copy)

            aggregated_entries.add(name)

            if category not in category_totals:
                category_totals[category] = {
                    "score": 0.0,
                    "fraction": 0.0,
                    "name": category
                }

            category_totals[category]["score"] += entry.get("score", 0)
            category_totals[category]["fraction"] += entry.get("fraction", 0)

        filtered_ca = [entry for entry in ca if entry["name"] not in aggregated_entries]

        # Step 3: add back aggregated category totals
        filtered_ca.extend(category_totals.values())

        return filtered_ca
    
    def caculate_total_biodiversity_loss_results(self,product_string) -> pd.DataFrame:
        """
        Calculates the total biodiversity loss by summing the contributions from occupation and transformation.
        """

        key_occupation = ('Biodiversity regionalized', 'Occupation', 'Biodiversity loss (LUBL)')
        key_transformation = ('Biodiversity regionalized', 'Transformation', 'Biodiversity loss (LUBL)')

        df_occupation = pd.DataFrame(self.results_contribution[product_string][key_occupation][0])
        df_transformation = pd.DataFrame(self.results_contribution[product_string][key_transformation][0])

        # Preserve original order from 'all'
        order = df_occupation["name"].tolist()
        df_occupation["order"] = range(len(df_occupation))
        df_transformation["order"] = df_transformation["name"].map({name: i for i, name in enumerate(order)})

        # Concatenate and sum scores by name
        df_total = pd.concat([df_occupation, df_transformation]).groupby("name", as_index=False).sum()

        # Sort by original order
        df_total = df_total.sort_values("order").drop(columns="order")

        # Recalculate fractions based on Overall score
        overall_score = df_total.loc[df_total["name"] == "Overall", "score"].iloc[0]
        df_total["fraction"] = df_total["score"] / overall_score

        return [df_total.to_dict(orient="records")]
    
    def assign_summarized_contributions_to_products(self, Products):
        """
        Summarize the contribution analysis results (e.g., by subprocess and impact category) for each product and assign them to the product's LCA_results attribute.
        """

        for idx, product in enumerate(Products):
            location = self.iso_mapping(product.sales_country)
            product.LCA_results["CA_score"] = self.summarize_ca_results(self.results_contribution[f'{product.name}, number {idx}, at retailer, {location}'],"score")
            product.LCA_results["CA_fraction"] = self.summarize_ca_results(self.results_contribution[f'{product.name}, number {idx}, at retailer, {location}'],"fraction")
    
    def iso_mapping(self, location) -> str:
        """
        Maps 3-letter ISO country codes to 2-letter ISO country codes using the provided mapping table.
        """

        iso_map = dict(zip(self.countries_weighted_distances["iso_d3"].iloc[0:225], self.countries_weighted_distances["iso_d2"].iloc[0:225]))
        if len(location) == 2:
            return location
        elif location in iso_map:
            return iso_map[location]
        else:
            raise RuntimeError(f'Origin country code {location} not found in distance mapping.')

    def summarize_ca_results(self,ca_results, value="score") -> pd.DataFrame:
        """
        Aggregates the contribution analysis results by subprocesses by creating a DataFrame with subprocesses as rows and impact categories as columns.
        """

        row_order = [
            'Overall',
            'Transport',
            'Packaging',
            'Product manufacturing',
            'Functional ingredients',
            'Bulk ingredients'
        ]

        impact_order = [
            'climate change',
            'land use',
            'water use',
            'acidification',
            'eutrophication',
            'GWP_100a - all',
            'GWP_100a - biogenic',
            'GWP_100a - fossil',
            'GWP_100a - land use change',
            'Particulate matter - health impacts (PMHI)',
            'Water stress - Annual',
            'Occupation - Biodiversity loss (LUBL)',
            'Transformation - Biodiversity loss (LUBL)',
            'Total - Biodiversity loss (LUBL)'
        ]
        
        rows = []

        for impact_key, impact_values in ca_results.items():
            impact_name = self.simplify_impact_name(impact_key[1], impact_key[2])
            if impact_name is None:
                continue

            for contrib in impact_values[0]:
                rows.append({
                    'subprocess': contrib['name'],
                    'impact': impact_name,
                    'value': contrib[value]
                })

        df = pd.DataFrame(rows)

        used_impacts = df["impact"].unique()
        impact_order_filtered = [i for i in impact_order if i in used_impacts]

        # Pivot to subprocess × impact
        summary = (
            df
            .pivot(index='subprocess', columns='impact', values='value')
            .reindex(index=row_order, columns=impact_order_filtered)
        )

        summary.index.name = None
        summary.columns.name = None

        return summary
    
    def simplify_impact_name(self, impact_key_1, impact_key_2) -> str:
        """
        Simplifies the impact category names based on the method and impact keys.
        """

        if 'climate change' in impact_key_2:
            return 'climate change'
        elif 'land use' in impact_key_2:
            return 'land use'
        elif 'water use' in impact_key_2:
            return 'water use'
        elif 'acidification' in impact_key_2:
            return 'acidification'
        elif 'eutrophication' in impact_key_2:
            return 'eutrophication'
        elif 'GWP_100a' in impact_key_1 and 'all' in impact_key_2:
            return 'GWP_100a - all'
        elif 'GWP_100a' in impact_key_1 and 'Biogenic' in impact_key_2:
            return 'GWP_100a - biogenic'
        elif 'GWP_100a' in impact_key_1 and 'Fossil' in impact_key_2:
            return 'GWP_100a - fossil'
        elif 'GWP_100a' in impact_key_1 and 'LUC' in impact_key_2:
            return 'GWP_100a - land use change'
        elif 'Particulate matter' in impact_key_1:
            return 'Particulate matter - health impacts (PMHI)'
        elif 'Water stress' in impact_key_1:
            return 'Water stress - Annual'
        elif 'Occupation' in impact_key_1:
            return 'Occupation - Biodiversity loss (LUBL)'
        elif 'Transformation' in impact_key_1:
            return 'Transformation - Biodiversity loss (LUBL)'
        elif 'Total' in impact_key_1 and "Biodiversity loss" in impact_key_2:
            return 'Total - Biodiversity loss (LUBL)'
        else:
            return None
    
    def get_ca_overview(self, Products_selected) -> pd.DataFrame:
        """
        Creates an overview table of the contribution analysis results for the selected products, with subprocesses as rows and impact categories as columns.
        """

        row_order = [
            "Overall",
            "Transport",
            "Packaging",
            "Product manufacturing",
            "Functional ingredients",
            "Bulk ingredients"
        ]

        # Columns (impact categories, left-right)
        impact_order = [
            'climate change',
            'land use',
            'water use',
            'acidification',
            'eutrophication',
            'GWP_100a - all',
            'GWP_100a - biogenic',
            'GWP_100a - fossil',
            'GWP_100a - land use change',
            'Particulate matter - health impacts (PMHI)',
            'Water stress - Annual',
            'Occupation - Biodiversity loss (LUBL)',
            'Transformation - Biodiversity loss (LUBL)',
            'Total - Biodiversity loss (LUBL)'
        ]

        # Step 1: collect all CA_fraction DataFrames
        dfs = []
        for product in Products_selected:
            df = product.LCA_results["CA_fraction"].copy()
            df["product"] = product.name  # optional: keep product name
            dfs.append(df)

        # Step 2: concatenate all products
        all_data = pd.concat(dfs, keys=range(len(dfs)), names=["product_id"])

        # Step 3: select only numeric columns (impact categories)
        numeric_cols = all_data.select_dtypes(include='number').columns
        all_numeric = all_data[numeric_cols]

        impact_order_filtered = [i for i in impact_order if i in all_numeric.columns]

        # Step 4: stack impact categories for grouping
        stacked = all_numeric.stack()  # index: product_id, subprocess, impact
        stacked.name = 'score'

        # Step 5: group by subprocess and impact, then compute statistics
        stats = stacked.groupby([stacked.index.get_level_values(1),  # subprocess
                                stacked.index.get_level_values(2)]  # impact
                                ).agg(['mean', 'median', 'min', 'max'])

        stats = stats.reindex(
            pd.MultiIndex.from_product(
                [row_order, impact_order_filtered],
                names=stats.index.names
            )
        )

        # Step 6: reset index for a clean flat table
        #stats = stats.reset_index()
        return stats