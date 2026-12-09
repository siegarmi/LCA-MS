import bw2data as bd
import bw2calc as bc
import numpy as np
from tqdm import tqdm
import pandas as pd
import bw2analyzer as bwa
import copy
import os
import json
from scipy.sparse.linalg import splu

class LCA:
    
    def __init__(self, methods: list[tuple], iterations: int = 10000, use_uncertainty: bool = False, regionalized: bool = None, name_suffix: str = ""):
        """
        Initialize the LCA class.

        methods: list of impact assessment methods to apply (e.g., [("IPCC_AR6", "climate change", "GWP_100a"), ("ReCiPe Midpoint (H)", "climate change", "GWP 100a")])
        iterations: number of Monte Carlo iterations to perform
        use_uncertainty: whether to use uncertainty distributions in the LCA calculations (if False, will use deterministic values)
        regionalized: True if the demands are product activities of a "..._regionalized" database (term keys then get the suffix);
                      None = detect from the database of the first demand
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
        self.regionalized = regionalized
        self.name_to_category = self._build_name_to_category()
        self.methods_out = self._output_methods()
        self.unit_scores = None
        self.sample_results = {}
        self.sample_check = None
        self._product_dict = None
        self._row_cache = {}
        self._exchange_cache = {}
        self.name_suffix = name_suffix

    def _key(self, product, idx) -> str:
        """Name of the product activity, including the scenario suffix."""
        return f'{product.name}, number {idx}, at retailer{self.name_suffix}'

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

            """ T = lca.technosphere_matrix
            rev_act_dict, rev_prod_dict, _ = lca.reverse_dict()

            rows, cols = np.where(np.isnan(T.toarray()))
            for row, col in zip(rows, cols):
                print(f"Act_key: {rev_act_dict[col]}")
                print(f"Exc_key: {rev_prod_dict[row]}") """
                

            for demand in self.demands:
                # Convert to integer ids instead of `bd.Node` objects
                lca.lci({key.id: value for key, value in demand.items()})
                demand_name = list(demand.keys())[0].get("name")
                for method in self.methods:
                    self.results_overall[demand_name][method].append(
                        (C_matrices[method] * lca.inventory).sum()
                    )
    
    def calculate_results_per_kg_protein(self, Products, list_of_selected_IDs = None):
        """
        Convert the overall results per kg of product to per kg of protein by dividing by the protein content of each product.
        """        

        self.results_overall_protein = copy.deepcopy(self.results_overall)
        for idx, product in enumerate(Products):
            if list_of_selected_IDs is None or product.id in list_of_selected_IDs:
                protein_content = product.protein
                for method, values in self.results_overall_protein[self._key(product, idx)].items():
                    self.results_overall_protein[self._key(product, idx)][method] = [v / protein_content * 100 for v in values]
    
    def assign_summarized_results_to_products(self, Products, list_of_selected_IDs = None):
        """
        Summarize the Monte Carlo results (e.g., mean, standard deviation, quantiles) for each product and assign them to the product's LCA_results attribute.
        """

        for idx, product in enumerate(Products):
            if list_of_selected_IDs is None or product.id in list_of_selected_IDs:
                product.LCA_results["mass"] = self.summarize_mc_results(self.results_overall[self._key(product, idx)])
                product.LCA_results["protein"] = self.summarize_mc_results(self.results_overall_protein[self._key(product, idx)])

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
    
    def ContributionAnalysis_slow(self, Products):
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
        name_to_category = self.name_to_category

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
            product.LCA_results["CA_score"] = self.summarize_ca_results(self.results_contribution[f'{self._key(product, idx)}, {location}'],"score")
            product.LCA_results["CA_fraction"] = self.summarize_ca_results(self.results_contribution[f'{self._key(product, idx)}, {location}'],"fraction")
    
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

    # ==================================================================================================
    # Pass 2: unit scores, fast contribution analysis and impacts of the sampled recipes
    #
    # Idea: the impact of a product is   sum over its inputs of  amount x unit score of the input,
    # where the unit score is the cumulative impact of one unit of that input activity. The unit scores of ALL
    # activities are obtained with one factorisation and one transposed solve per impact method. Impacts and
    # contributions of any recipe then need no further LCA calculation: they are a matrix product of the recipe
    # amounts (term table of Pass 1) and the unit scores.
    # ==================================================================================================

    PROCESSING_STEPS = [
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
    ROW_ORDER = ['Overall', 'Transport', 'Packaging', 'Product manufacturing', 'Functional ingredients', 'Bulk ingredients']
    IMPACT_ORDER = [
        'climate change', 'land use', 'water use', 'acidification', 'eutrophication',
        'GWP_100a - all', 'GWP_100a - biogenic', 'GWP_100a - fossil', 'GWP_100a - land use change',
        'Particulate matter - health impacts (PMHI)', 'Water stress - Annual',
        'Occupation - Biodiversity loss (LUBL)', 'Transformation - Biodiversity loss (LUBL)',
        'Total - Biodiversity loss (LUBL)'
    ]
    CATEGORY_ORDER = ['Transport', 'Packaging', 'Product manufacturing', 'Functional ingredients', 'Bulk ingredients']
    STATISTICS = ["mean", "sd", "5%", "25%", "50%", "75%", "95%", "min", "max"]
    BIODIVERSITY_OCCUPATION = ('Biodiversity regionalized', 'Occupation', 'Biodiversity loss (LUBL)')
    BIODIVERSITY_TRANSFORMATION = ('Biodiversity regionalized', 'Transformation', 'Biodiversity loss (LUBL)')
    BIODIVERSITY_TOTAL = ('Biodiversity regionalized', 'Total', 'Biodiversity loss (LUBL)')
    ROUNDING_BOUND = 0.006   # worst case of the 3-digit rounding relative to the gross contributions of a category
    CHECK_TOLERANCE = 0.01   # term table vs. the exchanges of the baseline product activity (3-digit rounding is about 0.5 %)

    # ---------------------------------------------------------------------------------------------- helpers

    def _build_name_to_category(self) -> dict:
        """
        Activity name -> category, built exactly as in summarize_contributions (inventory table + processing steps).
        """

        categories = self.data_inventory.copy()
        for activity_name in self.PROCESSING_STEPS:
            categories.loc[len(categories)] = [None, "Product manufacturing", activity_name]
        return dict(zip(categories["activity_name"], categories["type"]))

    def categorize(self, name):
        """
        Same rules and order as in summarize_contributions. Returns None for names without a category.
        """

        if name is None:
            return None
        lower = name.lower()
        if "transport" in lower:
            return "Transport"
        if "packaging" in lower:
            return "Packaging"
        if "at retailer" in lower:
            return "Overall"
        return self.name_to_category.get(name)

    @staticmethod
    def method_label(method):
        """
        Column label of a method, same rule as in summarize_mc_results.
        """

        if isinstance(method, tuple) and len(method) >= 3:
            if method[0] in ('IPCC_AR6', 'PM regionalized', 'AWARE regionalized', 'Biodiversity regionalized'):
                return f"{method[1]} - {method[2]}"
            return method[2]
        return method

    def _output_methods(self) -> list:
        """
        The methods plus the derived total biodiversity loss (occupation + transformation) when both are present.
        """

        methods = list(self.methods)
        if self.BIODIVERSITY_OCCUPATION in methods and self.BIODIVERSITY_TRANSFORMATION in methods:
            methods.append(self.BIODIVERSITY_TOTAL)
        return methods

    def _with_derived_total(self, values):
        """
        Appends the derived total biodiversity loss to the last axis (methods) of an array.
        """

        if len(self.methods_out) == len(self.methods):
            return values
        i = self.methods.index(self.BIODIVERSITY_OCCUPATION)
        j = self.methods.index(self.BIODIVERSITY_TRANSFORMATION)
        return np.concatenate([values, (values[..., i] + values[..., j])[..., None]], axis=-1)

    @staticmethod
    def _node_id(key):
        """
        Integer id of an activity key (database, code); None if it does not exist.
        """

        try:
            return bd.get_id(key)
        except Exception:
            try:
                return bd.get_activity(key).id
            except Exception:
                return None

    def _row_of(self, node_id, key):
        """
        Row of an activity in the technosphere matrix (works for integer-id and for key-based matrix dictionaries).
        """

        d = self._product_dict
        if node_id is not None and node_id in d:
            return d[node_id]
        if key is not None and tuple(key) in d:
            return d[tuple(key)]
        return None

    def _matrix_key(self, key):
        """
        Key of the activity in the database that is used for the calculation: the regionalized databases carry the
        suffix "_regionalized" and the same codes (see regionalize_db).
        """

        db, code = key
        if self.regionalized and not str(db).endswith("_regionalized"):
            return (f"{db}_regionalized", code)
        return (db, code)

    def _find_row(self, key):
        candidates = [self._matrix_key(key)]
        if candidates[0] != tuple(key):
            candidates.append(tuple(key))
        for candidate in candidates:
            row = self._row_of(self._node_id(candidate), candidate)
            if row is not None:
                return row
        return None

    def _term_rows(self, terms) -> np.ndarray:
        """
        Technosphere row of every term of a term table. Raises with the missing keys if some are not in the matrix.
        """

        pairs = list(zip(terms["key_db"], terms["key_code"]))
        rows = np.empty(len(pairs), dtype=int)
        missing = []
        for i, key in enumerate(pairs):
            if key not in self._row_cache:
                self._row_cache[key] = self._find_row(key)
            row = self._row_cache[key]
            if row is None:
                missing.append(key)
                row = -1
            rows[i] = row
        if missing:
            raise KeyError(f"{len(set(missing))} term keys are not in the technosphere matrix of this calculation "
                           f"(regionalized={self.regionalized}), e.g. {list(dict.fromkeys(missing))[:5]}. "
                           f"Were the databases written (and regionalized) after Pass 1?")
        return rows

    def _technosphere_exchanges(self, activity) -> list:
        """
        (name, location, amount, row) of every technosphere exchange of a product activity (cached).
        """

        if activity.id not in self._exchange_cache:
            rows = []
            for exc in activity.technosphere():
                node = exc.input
                row = self._row_of(node.id, node.key)
                if row is None:
                    raise KeyError(f"Input {node.key} of '{activity.get('name')}' is not in the technosphere matrix.")
                rows.append((node.get("name"), node.get("location"), float(exc["amount"]), row))
            self._exchange_cache[activity.id] = rows
        return self._exchange_cache[activity.id]

    # ----------------------------------------------------------------------------------------- unit scores

    def compute_unit_scores(self, check: bool = True):
        """
        Unit score of EVERY activity for every method: the cumulative impact of one unit of the activity.

        score(f) = r A^-1 f  with r = 1^T C B (characterised direct impact of every activity). Instead of solving for every
        activity separately, the transposed system A^T h = r^T is solved once per method: h[i] is the unit score of activity i.
        The technosphere matrix is factorised once for all methods.

        Result: self.unit_scores with shape [n_activities, n_methods]; row lookup through self._row_of.
        """

        if not self.demands:
            raise ValueError("Add at least one demand (add_demand) before computing unit scores.")
        activity = next(iter(self.demands[0]))
        if self.regionalized is None:
            self.regionalized = str(activity["database"]).endswith("_regionalized")

        lca = bc.LCA(demand={activity: 1}, method=self.methods[0])
        lca.lci()
        technosphere = lca.technosphere_matrix.tocsc()
        self._product_dict = lca.dicts.product if hasattr(lca, "dicts") else lca.product_dict
        self._row_cache = {}
        self._exchange_cache = {}

        print(f"Factorising the technosphere matrix ({technosphere.shape[0]} activities) ...")
        lu = splu(technosphere)

        unit_scores = np.zeros((technosphere.shape[0], len(self.methods)))
        self.unit_score_residuals = {}
        for j, method in enumerate(tqdm(self.methods, desc="Unit scores", unit="method")):
            lca.switch_method(method)
            direct = np.asarray((lca.characterization_matrix @ lca.biosphere_matrix).sum(axis=0)).ravel()
            h = lu.solve(direct, trans="T")
            if check:
                norm = np.linalg.norm(direct)
                residual = np.linalg.norm(technosphere.T @ h - direct) / norm if norm > 0 else 0.0
                self.unit_score_residuals[method] = residual
                if residual > 1e-5:
                    print(f"WARNING: large residual ({residual:.2e}) of the transposed solve for {method}.")
            unit_scores[:, j] = h
        self.unit_scores = unit_scores

    def check_unit_scores(self, tolerance: float = 1e-6) -> pd.DataFrame:
        """
        Compares the unit scores of the product activities with the results of MultiLCA (run MultiLCA first).
        Both come from the same matrices, so any difference is an error.
        """

        rows = []
        for demand in self.demands:
            activity = next(iter(demand))
            row = self._row_of(activity.id, activity.key)
            name = activity.get("name")
            for j, method in enumerate(self.methods):
                reference = self.results_overall[name][method][0]
                value = self.unit_scores[row, j]
                rel = (value - reference) / reference if reference else float("nan")
                rows.append({"product": name, "method": method, "multilca": reference, "unit_score": value, "rel_diff": rel,
                             "status": "OK" if (np.isnan(rel) and value == reference) or abs(rel) <= tolerance else "MISMATCH"})
        df = pd.DataFrame(rows)
        print(f"Unit scores vs MultiLCA: {int((df['status'] != 'OK').sum())} of {len(df)} comparisons differ (> {tolerance:g}).")
        return df

    # ------------------------------------------------------------------- baseline contributions (fast)

    def ContributionAnalysis(self, Products):
        """
        Contribution analysis of the baseline product activities, same output as before (self.results_contribution and
        product.LCA_results["CA_all_ingredients"]) but without any additional LCA calculation: the contribution of each direct
        input is amount x unit score. The previous implementation is kept as ContributionAnalysis_slow.
        """

        if self.unit_scores is None:
            self.compute_unit_scores()

        self.results_contribution = {
            f'{list(demand.keys())[0].get("name")}, {list(demand.keys())[0].get("location")}': {method: [] for method in self.methods}
            for demand in self.demands
        }

        for idx, product in enumerate(tqdm(Products, desc="Contributions", unit="product")):
            activity = list(self.demands[idx].keys())[0]
            product_string = f'{activity.get("name")}, {activity.get("location")}'
            product_row = self._row_of(activity.id, activity.key)
            exchanges = self._technosphere_exchanges(activity)

            biodiversity_method = False
            for j, method in enumerate(self.methods):
                if "Biodiversity" in method[0]:
                    biodiversity_method = True

                total = float(self.unit_scores[product_row, j])
                ca = [{"label": activity.get("name"), "parent": None, "key": activity.key, "name": activity.get("name"),
                       "location": activity.get("location"), "amount": 1.0, "score": total, "fraction": 1.0}]
                entries = []
                for name, location, amount, row in exchanges:
                    score = amount * float(self.unit_scores[row, j])
                    entries.append({"label": name, "parent": activity.get("name"), "key": None, "name": name,
                                    "location": location, "amount": amount, "score": score,
                                    "fraction": score / total if total else 0.0})
                ca.extend(entries)          # same order for every method: the order of the exchanges of the product activity

                product.LCA_results["CA_all_ingredients"][method] = []
                ca_summarized = self.summarize_contributions(ca, product, method)
                self.results_contribution[product_string][method].append(ca_summarized)
            if biodiversity_method:
                self.results_contribution[product_string][self.BIODIVERSITY_TOTAL] = self.caculate_total_biodiversity_loss_results(product_string)

    # --------------------------------------------------------------------------- impacts of sampled recipes

    @staticmethod
    def _column_amounts(samples, column_table):
        """
        Amount of every column (ingredient-origin pair) in every sampled recipe = ingredient quantity x share of the column.
        Returns (array [n_samples, n_columns], names with a positive quantity in some sample but without any column).
        """

        names = list(dict.fromkeys(n for s in samples for n, _ in s))
        if not names:
            return None, []
        position = {n: i for i, n in enumerate(names)}
        Q = np.zeros((len(samples), len(names)))
        for i, s in enumerate(samples):
            for n, q in s:
                Q[i, position[n]] += q
        col_names = list(column_table["name"])
        col_pos = np.array([position.get(n, -1) for n in col_names])
        A = np.where(col_pos[None, :] >= 0, Q[:, np.maximum(col_pos, 0)], 0.0) * np.asarray(column_table["share"], dtype=float)[None, :]
        have = set(col_names)
        missing = [n for n in names if n not in have and Q[:, position[n]].max() > 0]
        return A, missing

    @staticmethod
    def _term_amounts(terms, column_table, A):
        """
        Amount of every term of the term table in every recipe: coef x column amount for the rows that scale with an
        ingredient-origin, coef for the constant rows (manufacturing, packaging, delivery). Shape [n_recipes, n_terms].
        """

        coef = pd.to_numeric(terms["coef"], errors="coerce").to_numpy(float)
        col = pd.to_numeric(terms["column"], errors="coerce").to_numpy(float)
        is_col = ~np.isnan(col)
        position = {int(c): i for i, c in enumerate(column_table["column"])}
        pos = np.array([position[int(c)] for c in col[is_col]], dtype=int)
        X = np.tile(coef, (A.shape[0], 1))
        X[:, is_col] = A[:, pos] * coef[is_col]
        return X

    def calculate_recipe_samples(self, Products, check_tolerance: float = None) -> pd.DataFrame:
        """
        Impacts and contributions of the baseline recipe (from the term table) and of all sampled recipes of every product.

        Stored in self.sample_results[<activity name>] = {
            "categories": ["Overall", ...],                    axis 1 of the arrays
            "samples": array [n_samples, n_categories, n_methods(+derived total)],
            "baseline_terms": array [n_categories, n_methods]  the baseline recipe evaluated with the term table,
            "baseline_exchanges": same, from the exchanges of the baseline product activity,
            "missing": ingredient names without an origin column }
        Returns the check table (term table vs. baseline product activity), also stored as self.sample_check.
        """

        tolerance = self.CHECK_TOLERANCE if check_tolerance is None else check_tolerance
        if self.unit_scores is None:
            self.compute_unit_scores()

        self.sample_results = {}
        check_rows = []
        unmapped = set()

        for idx, product in enumerate(tqdm(Products, desc="Recipe samples", unit="product")):
            name = self._key(product, idx)
            terms = getattr(product, "impact_terms", None)
            columns = getattr(product, "impact_columns", None)
            samples = getattr(product, "ingredients_quantified_uncertainty", None)
            if terms is None or columns is None or len(terms) == 0 or not samples:
                print(f"Skipping '{name}': no term table or no sampled recipes.")
                continue

            activity = list(self.demands[idx].keys())[0]
            term_rows = self._term_rows(terms)
            U_terms = self.unit_scores[term_rows]                                   # [n_terms, n_methods]

            term_category = [self.categorize(a) or "Unmapped" for a in terms["activity"]]
            unmapped.update(a for a, c in zip(terms["activity"], term_category) if c == "Unmapped")
            present = set(term_category)
            cat_names = [c for c in self.CATEGORY_ORDER if c in present] + sorted(c for c in present if c not in self.CATEGORY_ORDER)
            cat_index = {c: np.array([i for i, t in enumerate(term_category) if t == c], dtype=int) for c in cat_names}
            categories = ["Overall"] + cat_names

            def aggregate(X):
                out = np.empty((X.shape[0], len(categories), U_terms.shape[1]))
                out[:, 0, :] = X @ U_terms
                for k, c in enumerate(cat_names):
                    out[:, k + 1, :] = X[:, cat_index[c]] @ U_terms[cat_index[c], :]
                return self._with_derived_total(out)

            A, missing = self._column_amounts(samples, columns)
            if A is None:
                print(f"Skipping '{name}': sampled recipes are empty.")
                continue
            if missing:
                print(f"WARNING '{name}': ingredients without an origin column (ignored in the samples): {missing}")
            A0 = np.asarray(columns["amount_baseline"], dtype=float)[None, :]

            samples_out = aggregate(self._term_amounts(terms, columns, A))
            baseline_terms = aggregate(self._term_amounts(terms, columns, A0))[0]

            # the same split from the exchanges of the real baseline product activity
            exchanges = self._technosphere_exchanges(activity)
            ex_scores = np.array([e[2] * self.unit_scores[e[3]] for e in exchanges]).reshape(len(exchanges), -1)
            ex_category = [self.categorize(e[0]) or "Unmapped" for e in exchanges]
            baseline_exchanges = np.zeros((len(categories), len(self.methods)))
            baseline_gross = np.zeros_like(baseline_exchanges)       # sum of |contributions|: scale of the rounding noise
            baseline_exchanges[0] = ex_scores.sum(axis=0)
            baseline_gross[0] = np.abs(ex_scores).sum(axis=0)
            for k, c in enumerate(cat_names):
                idxs = [i for i, t in enumerate(ex_category) if t == c]
                if idxs:
                    baseline_exchanges[k + 1] = ex_scores[idxs].sum(axis=0)
                    baseline_gross[k + 1] = np.abs(ex_scores[idxs]).sum(axis=0)
            baseline_exchanges = self._with_derived_total(baseline_exchanges)
            baseline_gross = self._with_derived_total(baseline_gross)

            product_row = self._row_of(activity.id, activity.key)
            product_score = self._with_derived_total(self.unit_scores[product_row][None, :])[0]

            for m_i, method in enumerate(self.methods_out):
                reference = abs(baseline_exchanges[0, m_i])
                for k, category in enumerate(categories):
                    ex, tm = baseline_exchanges[k, m_i], baseline_terms[k, m_i]
                    if abs(ex) < 1e-3 * reference and abs(tm) < 1e-3 * reference:
                        continue                                                    # negligible category
                    rel = (tm - ex) / ex if ex else float("nan")
                    gross = baseline_gross[k, m_i]
                    # The product activity carries amounts rounded to 3 significant digits (error up to 0.5 % per exchange), the term
                    # table does not. Where contributions of opposite sign cancel (biogenic CO2, LUC), the net value of a category can
                    # deviate by more than 0.5 %, but never by more than 0.5 % of the sum of the absolute contributions (gross).
                    ok = abs(tm - ex) <= max(tolerance * abs(ex), self.ROUNDING_BOUND * gross)
                    check_rows.append({"product": name, "method": self.method_label(method), "category": category,
                                       "from_exchanges": ex, "from_terms": tm, "rel_diff": rel,
                                       "diff_vs_gross": (tm - ex) / gross if gross else float("nan"),
                                       "status": "OK" if ok else "CHECK"})
                rel = (baseline_exchanges[0, m_i] - product_score[m_i]) / product_score[m_i] if product_score[m_i] else float("nan")
                check_rows.append({"product": name, "method": self.method_label(method), "category": "exchange sum vs product score",
                                   "from_exchanges": baseline_exchanges[0, m_i], "from_terms": product_score[m_i], "rel_diff": rel,
                                   "status": "OK" if (np.isnan(rel) or abs(rel) <= 1e-6) else "DIRECT EMISSIONS?"})

            self.sample_results[name] = {"categories": categories, "samples": samples_out, "baseline_terms": baseline_terms,
                                         "baseline_exchanges": baseline_exchanges, "missing": missing}

        if unmapped:
            print(f"Term activities without a category (counted in 'Overall' only): {sorted(unmapped)}")
        self.sample_check = pd.DataFrame(check_rows)
        if len(self.sample_check):
            flagged = self.sample_check[self.sample_check["status"] != "OK"]
            print(f"Term table vs baseline product activity: {len(flagged)} of {len(self.sample_check)} comparisons flagged "
                  f"(tolerance {tolerance:.1%}).")
        return self.sample_check

    # ----------------------------------------------------------------------------------- summaries / storage

    def _statistics(self, values) -> dict:
        """
        Summary statistics over the first axis (the sampled recipes), in the order of STATISTICS.
        """

        q = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        return {"mean": values.mean(axis=0), "sd": values.std(axis=0),
                "5%": q[0], "25%": q[1], "50%": q[2], "75%": q[3], "95%": q[4],
                "min": values.min(axis=0), "max": values.max(axis=0)}

    def _stats_frame(self, overall) -> pd.DataFrame:
        """
        overall: [n_samples, n_methods] -> DataFrame (statistics x impacts), same layout as summarize_mc_results.
        """

        stats = self._statistics(overall)
        labels = [self.method_label(m) for m in self.methods_out]
        return pd.DataFrame({label: [stats[s][j] for s in self.STATISTICS] for j, label in enumerate(labels)}, index=self.STATISTICS)

    def _layout_frame(self, values, categories) -> pd.DataFrame:
        """
        values: [n_categories, n_methods] -> DataFrame (subprocess x impact) in the layout of summarize_ca_results.
        """

        names = [self.simplify_impact_name(m[1], m[2]) for m in self.methods_out]
        df = pd.DataFrame(values, index=categories, columns=names)
        df = df.loc[:, [n is not None for n in names]]
        df = df.loc[:, ~df.columns.duplicated()]
        impacts = [i for i in self.IMPACT_ORDER if i in df.columns]
        df = df.reindex(index=self.ROW_ORDER, columns=impacts)
        df.index.name = None
        df.columns.name = None
        return df

    def assign_sample_results_to_products(self, Products):
        """
        Writes the summaries of the sampled recipes to product.LCA_results (the baseline entries are not touched):
            "samples_mass", "samples_protein"      statistics x impacts of the overall impact (per kg product / per kg protein)
            "samples_CA_score"                     {statistic: DataFrame(subprocess x impact)} contributions in absolute terms
            "samples_CA_fraction"                  {statistic: DataFrame(subprocess x impact)} share of every sample's own total
            "samples_n"                            number of sampled recipes
        """

        for idx, product in enumerate(Products):
            name = self._key(product, idx)
            res = self.sample_results.get(name)
            if res is None:
                continue
            S, categories = res["samples"], res["categories"]
            overall = S[:, 0, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                fractions = np.where(overall[:, None, :] != 0, S / overall[:, None, :], np.nan)
            stats_score, stats_fraction = self._statistics(S), self._statistics(fractions)

            product.LCA_results["samples_n"] = S.shape[0]
            product.LCA_results["samples_mass"] = self._stats_frame(overall)
            product.LCA_results["samples_protein"] = self._stats_frame(overall / product.protein * 100)
            product.LCA_results["samples_CA_score"] = {s: self._layout_frame(stats_score[s], categories) for s in self.STATISTICS}
            product.LCA_results["samples_CA_fraction"] = {s: self._layout_frame(stats_fraction[s], categories) for s in self.STATISTICS}

    def sample_summary_table(self, Products, value: str = "score") -> pd.DataFrame:
        """
        One tidy table for all products: product, subprocess, impact and all statistics (for plots and export).
        value: "score" or "fraction".
        """

        key = "samples_CA_score" if value == "score" else "samples_CA_fraction"
        tables = []
        for product in Products:
            stats = product.LCA_results.get(key)
            if not stats:
                continue
            frames = []
            for stat, df in stats.items():
                long = (df.rename_axis(index="subprocess", columns="impact").reset_index()
                          .melt(id_vars="subprocess", var_name="impact", value_name=stat).set_index(["subprocess", "impact"]))
                frames.append(long)
            wide = pd.concat(frames, axis=1).reset_index()
            wide.insert(0, "product", product.name)
            wide.insert(1, "n_samples", product.LCA_results.get("samples_n"))
            tables.append(wide)
        return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

    def save_sample_results(self, path: str = "Outputs/lca_recipe_samples.npz", Products=None):
        """
        Stores the raw arrays of all products in one compressed file (axes: sample x category x impact), together with
        the baseline of the real product activity ("baseline_exchanges", what the baseline results of the project are based on),
        the baseline from the term table and, if Products is given, the protein content (g / 100 g) of every product.
        """

        protein = {}
        if Products is not None:
            for idx, product in enumerate(Products):
                value = getattr(product, "protein", None)
                protein[self._key(product, idx)] = None if value is None else float(value)

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        meta = {"methods": [list(m) for m in self.methods_out], "products": {}}
        arrays = {}
        for k, (name, res) in enumerate(self.sample_results.items()):
            arrays[f"samples_{k}"] = res["samples"]
            arrays[f"baseline_terms_{k}"] = res["baseline_terms"]
            arrays[f"baseline_exchanges_{k}"] = res["baseline_exchanges"]
            meta["products"][str(k)] = {"name": name, "categories": res["categories"], "protein": protein.get(name)}
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)

    @staticmethod
    def load_sample_results(path: str) -> dict:
        """
        Reads a file written by save_sample_results:
        {"methods": [...], "products": {name: {"categories", "samples", "baseline_terms", "baseline_exchanges", "protein"}}}.
        """

        data = np.load(path, allow_pickle=False)
        meta = json.loads(data["meta"].item())
        out = {"methods": [tuple(m) for m in meta["methods"]], "products": {}}
        for k, info in meta["products"].items():
            out["products"][info["name"]] = {
                "categories": info["categories"], "samples": data[f"samples_{k}"],
                "baseline_terms": data[f"baseline_terms_{k}"],
                "baseline_exchanges": data[f"baseline_exchanges_{k}"] if f"baseline_exchanges_{k}" in data.files else None,
                "protein": info.get("protein")}
        return out
