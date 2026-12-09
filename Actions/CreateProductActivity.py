import numpy as np
import pandas as pd
import wurst.searching as ws
from bw2io.utils import activity_hash
import scipy.stats as stats
from typing import Tuple
from collections import defaultdict
class CreateProductActivity:

    def __init__(self):
        """
        Initializes the CreateProductActivity class, which is responsible for creating a product activity in the database based on the provided product information.
        It loads necessary data from CSV files, including life cycle inventory data, production country information, and distance data for transport calculations.
        It also initializes various attributes to store information about the sales country, production country, product activity, processing activities,
        transport parameters, and waste parameters."""

        self.data_inventory = pd.read_csv("Data/life_cycle_inventory/inventory_additional_information.csv", sep=None, engine="python", skiprows=1, header=0, usecols=[0,2,4,5,6])
        self.production_countries = pd.read_csv("Data/value_chain_creation/Producer_information_ingredient_origin.csv", sep=None, engine="python", header = 0, usecols = [0,1])
        self.countries_weighted_distances = pd.read_csv("Data/distances/dist_cepii.csv", sep=None, engine="python", usecols=[0,2,3,4,7], encoding="utf-8-sig")
        self.sea_and_road_distances = pd.read_csv("Data/distances/CERDI_seadistance.csv", sep=None, engine="python", usecols=[0,2,4,5,6,7,8], encoding="utf-8-sig")
        self.sales_country = None
        self.production_country = None
        self.product_activity = None
        self.processing_activities = []
        self.processing_amounts = {}
        self.transport_tkm_road_uncooled = []
        self.transport_tkm_road_cooled = []
        self.transport_tkm_maritime_uncooled = []
        self.transport_tkm_maritime_cooled = []
        self.transport_tkm_domestic_cooled = []
        self.transport_tkm_domestic_uncooled = []
        self.waste_parameters = None
        self._transport_cache = {}      # transport market activities, looked up once
        self._reset_term_recorder()

    def reset(self):
        """
        Resets the attributes of the CreateProductActivity class to their initial state.
        This method is useful for clearing any previously stored information and preparing the class for creating a new product activity.
        """

        self.sales_country = None
        self.production_country = None
        self.product_activity = None
        self.processing_activities = []
        self.processing_amounts = {}
        self.transport_tkm_road_uncooled = []
        self.transport_tkm_road_cooled = []
        self.transport_tkm_maritime_uncooled = []
        self.transport_tkm_maritime_cooled = []
        self.transport_tkm_domestic_cooled = []
        self.transport_tkm_domestic_uncooled = []
        self.waste_parameters = None
        self._reset_term_recorder()

    @staticmethod
    def round_sig(x, sig=3) -> float:
        """
        Rounds a number to a specified number of significant figures.
        """

        if np.isnan(x):
            return np.nan
        if x == 0:
            return 0

        return np.round(x, sig - int(np.floor(np.log10(abs(x)))) - 1)

    def iso_mapping(self, location) -> str:
        """
        Maps a given ISO3 country code to its corresponding ISO2 code using a mapping table.
        """

        iso_map = dict(zip(self.countries_weighted_distances["iso_d3"].iloc[0:225], self.countries_weighted_distances["iso_d2"].iloc[0:225]))
        if len(location) == 2:
            return location
        elif location in iso_map:
            return iso_map[location]
        else:
            raise RuntimeError(f'Origin country code {location} not found in distance mapping.')

    def set_production_country(self,product):
        """
        Sets the production country in ISO2 for the product activity after iso mapping the provided product information.
        """

        production_country_iso3 = product.location_production
        self.production_country = self.iso_mapping(production_country_iso3)

    def set_sales_country(self,product):
        """
        Sets the sales country in ISO2 for the product activity after iso mapping the provided product information.
        """

        sales_country_iso3 = product.sales_country
        self.sales_country = self.iso_mapping(sales_country_iso3)

    def calculate_transport_tkms(self, transported_amount, origin, destination = None) -> Tuple[float, float, float]:
        """
        Calculates the transport ton-kilometers (tkm) for the given transported amount, origin, and destination.
        It considers both domestic and international transport scenarios, using average internal distances for domestic transport and distances between capitals for international transport.
        Road and maritime transport are considered for international transport (shorter option selected), while only road transport is considered for domestic transport.
        The method returns the calculated tkm for road transport, maritime transport, and total domestic transport.
        """

        if destination is None:
            destination = self.production_country

        road_dist_origin = self.internal_distance(origin)
        road_dist_dest = self.internal_distance(destination)

        #if domestic transport, use only average distance within the country
        if origin == destination:
            road_transport = transported_amount * road_dist_origin / 1000 #division by 1000 to get from kg to ton
            total_domestic_transport = road_transport
            maritime_transport = 0
        #if international transport, use average distance within the countries + distance between capitals of countries
        else:
            row_transport = self.sea_and_road_distances[(self.sea_and_road_distances["iso_o2"] == origin) & (self.sea_and_road_distances["iso_d2"] == destination)]
            if row_transport.empty:
                raise RuntimeError(f'Transport distance from {origin} to {destination} not found in distance data.')
            
            #if shortest distance is by sea, use maritime and road transport, else only road transport
            if row_transport.iloc[0]["short"] == 0:
                road_distance = np.nansum([row_transport.iloc[0]["capitalport1"],row_transport.iloc[0]["capitalport2"],road_dist_origin,road_dist_dest])
                
                maritime_transport = transported_amount * row_transport.iloc[0]["seadistance"] / 1000 #division by 1000 to get from kg to ton
            else:
                road_distance = np.nansum([row_transport.iloc[0]["roaddistance"],road_dist_origin,road_dist_dest])
                maritime_transport = 0
            road_transport = transported_amount * road_distance / 1000 #division by 1000 to get from kg to ton
            total_domestic_transport = np.nansum([road_dist_origin,road_dist_dest]) * transported_amount / 1000 #division by 1000 to get from kg to ton
        
        return road_transport, maritime_transport, total_domestic_transport

    def internal_distance(self, country):
        """
        Retrieves the internal transport distance for a given country from the distance data.
        It first attempts to get the population-weighted distance (distwces) and if that is not available, it falls back to the average internal distance (dist).
        The method also applies a multiplication factor of 1.2 to translate geodesic distance into road distance on Schnabel and Lohse (2011).
        """

        #get population weighted (if available) otherwise average internal distance for a single country
        row = self.countries_weighted_distances[
            (self.countries_weighted_distances["iso_d2"] == country) &
            (self.countries_weighted_distances["iso_o2"] == country)
        ]
        if row.empty:
            raise RuntimeError(f"Internal transport distance for {country} not found.")

        val_weighted = row.iloc[0]["distwces"]
        val_average  = row.iloc[0]["dist"]

        for val in (val_weighted, val_average):
            if isinstance(val, (int, float)) and np.isfinite(val) and val > 0:
                return val * 1.2 # multiplication by 1.2 to account for non-straight transport routes and detours based on Schnabel and Lohse, 2011)

        raise RuntimeError(
            f"No valid internal distance for {country}: "
            f"distwces={val_weighted}, dist={val_average}"
        )

    def get_processing_amounts(self, ingredient):
        """
        Retrieves the additional pre-processing steps and their corresponding amounts for a given ingredient from the inventory data.
        """

        additional_processes = self.data_inventory.loc[self.data_inventory["ingredient_name"].str.lower() == ingredient["name"].lower(), "additional_processes"].iloc[0]
        if isinstance(additional_processes, str):
            additional_processes = [p.strip() for p in additional_processes.split(";")]
            for process in additional_processes:
                self.processing_amounts[process] = self.processing_amounts.get(process, 0) + ingredient["amount"]

    def create(self, idx, product, scenario="baseline"):
        """
        Creates a product activity in the database based on the provided product information.
        """
        SCENARIO_SUFFIX = {"baseline": "", "no_company_info": ", no company info", "marginal_suppliers": ", marginal suppliers"}
        name = f'{product.name}, number {idx}, at retailer{SCENARIO_SUFFIX[scenario]}'

        self.product_activity = {
            "classifications": [],
            "comment": f"This activity includes the manufacturing of the product {product.name} in {product.location_production} considering all ingredients and processing steps, packaging, and its delivery to a supermarket in {product.sales_country}. This activity was created based on ingredient supply chains of the {scenario} scenario.",
            "location": self.sales_country,
            "database": "meat_substitutes_new",
            "code": None,
            "categories": None,
            "name": name,
            "reference product": f'{product.name}',
            "unit": "kilogram",
            "exchanges": []
        }
        self.product_activity["code"] = activity_hash(self.product_activity)

        production_exchange = {
            "amount": 1,
            "uncertainty type": 0,
            "loc": 1,
            "type": "production",
            "production volume": None,
            "product": f'{product.name}',
            "name": name,
            "unit": "kilogram",
            "location": self.sales_country,
            "database": "meat_substitutes_new"
        }
        self.product_activity["exchanges"].append(production_exchange)
    
    def add_exchange(self, exchange_activity, parameters, group=None, tag=None):
        """
        Adds an exchange to the product activity based on the provided exchange activity and parameters.
        group / tag label the exchange (ingredient, processing, transport, manufacturing, packaging, delivery) so that it
        is recorded in self.baseline_exchanges; the term table is checked against these recorded exchanges.
        """

        exchange = {
                "amount": self.round_sig(parameters["amount"]),
                "uncertainty type": parameters["uncertainty type"],
                "loc": self.round_sig(parameters["loc"]),
                "scale": self.round_sig(parameters["scale"]),
                "shape": self.round_sig(parameters["shape"]),
                "minimum": self.round_sig(parameters["minimum"]),
                "maximum": self.round_sig(parameters["maximum"]),
                "type": "technosphere",
                "production volume": None,
                "product": exchange_activity.get("reference product"),
                "name": exchange_activity.get("name"),
                "unit": exchange_activity.get("unit"),
                "location": exchange_activity.get("location"),
                "database": exchange_activity.get("database"),
                "input": (exchange_activity.get("database"), exchange_activity.get("code")),
                "output": (self.product_activity.get("database"), self.product_activity.get("code"))
            }
        self.product_activity["exchanges"].append(exchange)
        self.baseline_exchanges.append({
            "group": group, "tag": tag, "key": exchange["input"], "name": exchange["name"],
            "location": exchange["location"], "amount": exchange["amount"],
            "uncertainty type": exchange["uncertainty type"], "loc": exchange["loc"], "scale": exchange["scale"],
            "shape": exchange["shape"], "minimum": exchange["minimum"], "maximum": exchange["maximum"]
        })
    
    def scale_amount_with_waste_parameters(self, amount) -> dict:
        """
        Scales the given amount based on the waste parameters defined for the manufacturing technologies used for the product activity.
        """

        if self.waste_parameters["uncertainty type"] == 9: #gamma
            parameters = {
                "amount": self.waste_parameters["amount"] * amount,
                "uncertainty type": self.waste_parameters["uncertainty type"],
                "loc": self.waste_parameters["loc"] * amount,
                "scale": self.waste_parameters["scale"] * amount,
                "shape": self.waste_parameters["shape"],
                "minimum": self.waste_parameters["minimum"],
                "maximum": self.waste_parameters["maximum"]
            }
        else: #triangular
            parameters = {
                "amount": self.waste_parameters["amount"] * amount,
                "uncertainty type": self.waste_parameters["uncertainty type"],
                "loc": self.waste_parameters["loc"] * amount,
                "scale": self.waste_parameters["scale"],
                "shape": self.waste_parameters["shape"],
                "minimum": self.waste_parameters["minimum"] * amount,
                "maximum": self.waste_parameters["maximum"] * amount
            }
        
        return parameters

    def add_packaging_exchange(self, msdb):
        """
        Adds an exchange for the packaging of the product activity based on a representative packaging activity from the life cycle inventory.
        """

        packaging_activity = list(ws.get_many(msdb, 
                ws.contains("name","meat (substitute) packaging"),
                ws.equals("location", "RER")
            ))[0]
        
        parameters = {
            "amount": 1,
            "uncertainty type": 0,
            "loc": 1,
            "scale": np.nan,
            "shape": np.nan,
            "minimum": np.nan,
            "maximum": np.nan
        }

        self.add_exchange(packaging_activity, parameters, group="packaging")

    def add_ingredient_exchange(self, ingredient_activity, amount):
        """
        Adds an exchange for a given ingredient activity and amount to the product activity, scaling the amount based on the waste parameters.
        """

        input_parameters = self.scale_amount_with_waste_parameters(amount)
        self.add_exchange(ingredient_activity, input_parameters, group="ingredient")

    def add_processing_exchanges(self):
        """
        Adds exchanges for the processing activities of the product activity, scaling the amounts based on the waste parameters.
        """

        for processing_activity in self.processing_activities:
            input_parameters = self.scale_amount_with_waste_parameters(self.processing_amounts[processing_activity["name"]])

            self.add_exchange(processing_activity, input_parameters, group="processing")
    
    def add_ingredient_transport_exchanges(self, eidb):
        """
        Adds exchanges for the transport of ingredients to the product activity based on the calculated transport ton-kilometers (tkm) for road and maritime transport,
        both cooled and uncooled transport are considered depending on the ingredient.
        """

        for is_road, is_cooled, tkm_list in [
            (True, False, self.transport_tkm_road_uncooled),
            (True, True, self.transport_tkm_road_cooled),
            (False, False, self.transport_tkm_maritime_uncooled),
            (False, True, self.transport_tkm_maritime_cooled),
        ]:
            if sum(tkm_list) > 0:
                transport_activity = self.get_transport_activity(eidb, is_road, is_cooled)
                transport_parameters = self.calculate_transport_parameters(is_road = is_road, is_cooled = is_cooled)
                self.add_exchange(transport_activity, transport_parameters, group="transport", tag=self.transport_tag(is_road, is_cooled))
    
    def calculate_transport_parameters(self, is_road, is_cooled) -> dict:
        """
        Calculates the transport parameters for either road or maritime transport, considering whether the transport is cooled or uncooled.
        """
        
        rng = np.random.RandomState(42)   # local generator: same draws as np.random.seed(42), but the global random state is left untouched

        #create random numbers based on transport parameters
        if is_road:
            road_list = (self.transport_tkm_road_cooled if is_cooled else self.transport_tkm_road_uncooled)
            domestic_list = (self.transport_tkm_domestic_cooled if is_cooled else self.transport_tkm_domestic_uncooled)
            transport_parameters = {
                "amount": sum(road_list),
                "uncertainty type": 5,
                "loc": sum(road_list),
                "scale": np.nan,
                "shape": np.nan,
                "minimum": sum(road_list) - sum(domestic_list),
                "maximum": sum(road_list) + sum(domestic_list)
            }
            distribution_1 = rng.triangular(sum(road_list) - sum(domestic_list),sum(road_list),sum(road_list) + sum(domestic_list),size=10000)
        else:
            maritime_list = (self.transport_tkm_maritime_cooled if is_cooled else self.transport_tkm_maritime_uncooled)
            transport_parameters = {
                "amount": sum(maritime_list) * 1.1,
                "uncertainty type": 5,
                "loc": sum(maritime_list) * 1.1,
                "scale": np.nan,
                "shape": np.nan,
                "minimum": sum(maritime_list),
                "maximum": sum(maritime_list) * 1.2
            }
            distribution_1 = rng.triangular(sum(maritime_list),sum(maritime_list) * 1.1,sum(maritime_list) * 1.2,size=10000)

        #create random numbers based on waste parameters (to scale reqiured amount of transported input materials)
        if self.waste_parameters["uncertainty type"] == 0: #fixed
            return transport_parameters
        elif self.waste_parameters["uncertainty type"] == 5: #triangular
            distribution_2 = rng.triangular(self.waste_parameters["minimum"],self.waste_parameters["loc"],self.waste_parameters["maximum"],size=10000)
        else: #gamma
            distribution_2 = rng.gamma(self.waste_parameters["shape"], self.waste_parameters["scale"], size=10000) + self.waste_parameters["loc"]

        resulting_distribution = distribution_1 * distribution_2

        def aic(loglike, k):
            return 2 * k - 2 * loglike

        candidates = {
            "gamma": stats.gamma,
            "weibull_min": stats.weibull_min,
            "triangular": stats.triang
        }

        best_fit = None
        best_aic = np.inf

        for name, dist in candidates.items():
            try:
                params = dist.fit(resulting_distribution)
                loglike = np.sum(dist.logpdf(resulting_distribution, *params))
                score = aic(loglike, len(params))
                
                if score < best_aic:
                    best_aic = score
                    best_fit = (name, params)
            
            except Exception:
                continue

        if best_fit is None:
            raise RuntimeError("No distribution fit succeeded.")

        name, params = best_fit

        resulting_parameters = {
            "amount": float(np.mean(resulting_distribution))
        }

        if name == "triangular":
            c, loc, scale = params
            resulting_parameters.update({
                "uncertainty type": 5,
                "minimum": loc,
                "mode": loc + c * scale,
                "maximum": loc + scale,
                "loc": loc + c * scale,
                "scale": np.nan,
                "shape": np.nan
            })

        elif name == "gamma":
            shape, loc, scale = params
            resulting_parameters.update({
                "uncertainty type": 9,
                "shape": shape,
                "loc": loc,
                "scale": scale,
                "minimum": np.nan,
                "maximum": np.nan
            })

        elif name == "weibull_min":
            shape, loc, scale = params
            resulting_parameters.update({
                "uncertainty type": 8,
                "shape": shape,
                "loc": loc,
                "scale": scale,
                "minimum": np.nan,
                "maximum": np.nan
            })

        return resulting_parameters

    def add_product_delivery_exchanges(self, eidb, delivery_tkm_road, delivery_tkm_sea, delivery_tkm_domestic):
        """
        Adds exchanges for the delivery of the product to the retailer based on the calculated transport ton-kilometers (tkm) for road and maritime transport.
        """

        if delivery_tkm_sea > 0:
            sea_transport_activity = list(ws.get_many(eidb, 
                ws.contains("name","market for transport, freight, sea, container ship with reefer, heavy fuel oil, cooling"),
                ws.equals("location", "GLO")
            ))[0]

            parameters = {
                "amount": sum([delivery_tkm_sea]) * 1.1,
                "uncertainty type": 5,
                "loc": sum([delivery_tkm_sea]) * 1.1,
                "scale": np.nan,
                "shape": np.nan,
                "minimum": sum([delivery_tkm_sea]),
                "maximum": sum([delivery_tkm_sea]) * 1.2
            }
            self.add_exchange(sea_transport_activity,parameters,group="delivery",tag="sea")

        if delivery_tkm_road > 0:
            road_transport_activity = list(ws.get_many(eidb, 
                ws.contains("name","market for transport, freight, lorry with reefer, diesel, cooling, fleet average"),
                ws.equals("location", "GLO")
            ))[0]

            parameters = {
                "amount": sum([delivery_tkm_road]),
                "uncertainty type": 5,
                "loc": sum([delivery_tkm_road]),
                "scale": np.nan,
                "shape": np.nan,
                "minimum": sum([delivery_tkm_road]) - sum([delivery_tkm_domestic]),
                "maximum": sum([delivery_tkm_road]) + sum([delivery_tkm_domestic])
            }
            self.add_exchange(road_transport_activity,parameters,group="delivery",tag="road")

    def specify_manufacturing_technology(self, technology, product_type) -> str:
        """
        Specifies the manufacturing technology used for the product activity based on the provided technology and product type.
        """

        if technology == "HME":
            return "high moisture extrusion"
        elif technology == "LME":
            return "low moisture extrusion"
        elif technology == "moulding" and product_type == "sausage":
            return "moulding sausages"
        elif technology == "moulding" and product_type == "deli":
            return "moulding deli"
        elif technology == "moulding":
            return "moulding shapes"
        else:
            return technology

    def get_waste_parameters(self, technologies):
        """
        Determines the waste parameters for the product activity based on the manufacturing technologies used.
        """

        if ("LME" in technologies or "HME" in technologies) and "moulding" not in technologies:
            self.waste_parameters = {
                "amount": 1.1,
                "uncertainty type": 5,
                "loc": 1.1,
                "scale": np.nan,
                "shape": np.nan,
                "minimum": 1.05,
                "maximum": 1.2
            }
        elif "LME" not in technologies and "HME" not in technologies and "moulding" in technologies:
            self.waste_parameters = {
                "amount": 1.025,
                "uncertainty type": 5,
                "loc": 1.025,
                "scale": np.nan,
                "shape": np.nan,
                "minimum": 1.0,
                "maximum": 1.05
            }
        elif ("LME" in technologies or "HME" in technologies) and "moulding" in technologies:
            self.waste_parameters = {
                "amount": 1.1275,
                "uncertainty type": 9,
                "loc": 0.989,
                "scale": 0.00747688,
                "shape": 20.7961,
                "minimum": np.nan,
                "maximum": np.nan
            }
        else:
            self.waste_parameters = {
                "amount": 1,
                "uncertainty type": 0,
                "loc": 1,
                "scale": np.nan,
                "shape": np.nan,
                "minimum": np.nan,
                "maximum": np.nan
            }

    # ==================================================================================================
    # Term table: how the exchanges of the product activity scale with the recipe.
    # It is recorded while the baseline product activity is built and is used later to calculate impacts and
    # contributions for the sampled recipes without building new activities.
    # ==================================================================================================

    TRANSPORT_ACTIVITY_NAMES = {
        (True, False): "market group for transport, freight, lorry, diesel, unspecified",
        (True, True): "market for transport, freight, lorry with reefer, diesel, cooling, fleet average",
        (False, False): "market for transport, freight, sea, container ship, heavy fuel oil",
        (False, True): "market for transport, freight, sea, container ship with reefer, heavy fuel oil, cooling",
    }
    TERM_TOLERANCE = 1e-6        # relative tolerance for the exact comparisons (the 3-digit rounding of add_exchange is mirrored)
    TRANSPORT_TOLERANCE = 0.02   # calibrated transport factor vs. analytic expectation (Monte Carlo noise and rounding)

    def _reset_term_recorder(self):
        """Clears everything recorded for the term table (called for every new product)."""

        self.baseline_exchanges = []   # every exchange added to the baseline product activity (group, key, amount, uncertainty)
        self.columns = []              # one entry per ingredient-origin pair (main split and reference split)
        self.factors = {}
        self.term_table = None
        self.column_table = None
        self.term_check = None

    @staticmethod
    def transport_tag(is_road, is_cooled) -> str:
        return f"{'road' if is_road else 'sea'}_{'cooled' if is_cooled else 'uncooled'}"

    @staticmethod
    def activity_key(activity):
        """(database, code) of an activity, None if there is no activity."""

        if not activity:
            return None
        return (activity.get("database"), activity.get("code"))

    def get_transport_activity(self, eidb, is_road, is_cooled) -> dict:
        """
        Returns the transport market activity for road/sea and cooled/uncooled transport (looked up once and cached).
        """

        key = (is_road, is_cooled)
        if key not in self._transport_cache:
            self._transport_cache[key] = list(ws.get_many(eidb,
                ws.contains("name", self.TRANSPORT_ACTIVITY_NAMES[key]),
                ws.equals("location", "GLO")
            ))[0]
        return self._transport_cache[key]

    def get_cooled_flag(self, ingredient_name):
        """
        Same lookup as in the product loop: "no" unless the inventory table lists the ingredient as transported cooled.
        """

        try:
            return self.data_inventory.loc[self.data_inventory["ingredient_name"] == ingredient_name, "cooled_transport"].iloc[0]
        except Exception:
            return "no"

    def waste_mean(self) -> float:
        """
        Mean of the waste factor as it enters the transport amounts in calculate_transport_parameters
        (fixed waste: no waste is applied to transport; triangular: mean of the triangle; gamma: shape * scale + loc).
        """

        wp = self.waste_parameters
        if wp["uncertainty type"] == 0:
            return 1.0
        if wp["uncertainty type"] == 5:
            return (wp["minimum"] + wp["loc"] + wp["maximum"]) / 3.0
        return wp["shape"] * wp["scale"] + wp["loc"]

    def record_column(self, ingredient, ingredient_activity, processing_activities, in_main=True):
        """
        Records one ingredient-origin pair ("column") with everything needed to scale its exchanges with the recipe:
        the ingredient activity, its pre-processing activities, the cooled flag and the transport tkm per kg.
        Call directly after ActivityGenerator.run (the origin is ISO2 at that point).
        in_main=False for the reference split (ingredients that are 0 in the main solution): they are recorded for the
        sampled recipes only and never enter the baseline product activity.
        """

        road, sea, domestic = self.calculate_transport_tkms(1.0, ingredient["origin"])
        self.columns.append({
            "column": len(self.columns),
            "name": ingredient["name"],
            "origin": ingredient["origin"],
            "in_main": bool(in_main),
            "amount_baseline": float(ingredient["amount"]) if in_main else 0.0,
            "amount_split": float(ingredient["amount"]),      # basis for the share of this origin within its ingredient
            "ingredient_activity": ingredient_activity.get("name") if ingredient_activity else None,
            "ingredient_location": ingredient_activity.get("location") if ingredient_activity else None,
            "ingredient_key": self.activity_key(ingredient_activity),
            "processing": [{"name": p.get("name"), "location": p.get("location"), "key": self.activity_key(p)}
                           for p in processing_activities],
            "cooled": self.get_cooled_flag(ingredient["name"]) != "no",
            "tkm_road_per_kg": float(road),
            "tkm_sea_per_kg": float(sea),
            "tkm_domestic_per_kg": float(domestic),
        })

    def convert_origins_to_iso2(self, split_lists):
        """
        Converts the origins of a list of origin splits (e.g. all sampled recipes) from ISO3 to ISO2 in place,
        with the same mapping table as ActivityGenerator.iso_mapping (built once).
        """

        iso_map = dict(zip(self.countries_weighted_distances["iso_d3"].iloc[0:225], self.countries_weighted_distances["iso_d2"].iloc[0:225]))
        for split in split_lists:
            for entry in split:
                origin = entry.get("origin")
                if origin is None or len(origin) == 2:
                    continue
                if origin in iso_map:
                    entry["origin"] = iso_map[origin]
                else:
                    raise RuntimeError(f'Origin country code {origin} not found in distance mapping.')

    @staticmethod
    def sample_column_amounts(samples, column_table):
        """
        Amounts of every column (ingredient-origin pair) in every sampled recipe = ingredient quantity x share of the column.
        samples: product.ingredients_quantified_uncertainty ([[(name, quantity), ...], ...]), column_table: product.impact_columns.
        Returns (array [n_samples, n_columns], names with a positive quantity in some sample but without any column).
        """

        if not samples or column_table is None or len(column_table) == 0:
            return None, []
        names = list(dict.fromkeys(n for s in samples for n, _ in s))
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

    def finalize_terms(self, eidb, product):
        """
        Builds the term table once all exchanges of the baseline product activity have been added, checks it against the
        recorded baseline exchanges and stores the results on the product:
        impact_terms, impact_columns, impact_factors, impact_term_check.

        Term table: every row is "this much of this activity is needed per kg of this ingredient-origin (or per kg of product)".
        The amount of a term for a recipe is coef x amount of the ingredient-origin (coef only for the constant rows).
        """

        samples_split = getattr(product, "ingredients_quantified_uncertainty_origin", None)
        if samples_split:
            self.convert_origins_to_iso2(samples_split)

        if not self.columns:
            self.term_table, self.column_table, self.term_check = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            product.impact_terms, product.impact_columns = self.term_table, self.column_table
            product.impact_factors, product.impact_term_check = {}, self.term_check
            return

        # share of every origin within its ingredient
        total, count = defaultdict(float), defaultdict(int)
        for c in self.columns:
            total[c["name"]] += c["amount_split"]
            count[c["name"]] += 1
        for c in self.columns:
            c["share"] = c["amount_split"] / total[c["name"]] if total[c["name"]] > 0 else 1.0 / count[c["name"]]

        # distributions of the random factors (the waste parameters are those of the product)
        wp = self.waste_parameters
        w = float(wp["amount"])
        wmean = self.waste_mean()
        self.factors = {
            "waste": dict(wp),
            "road_distance": {"distribution": "triangular", "minimum": "1 - D/R", "mode": 1.0, "maximum": "1 + D/R",
                              "note": "R = sum(tkm_road_per_kg * amount), D = sum(tkm_domestic_per_kg * amount) of the recipe; road transport = R * road_distance * waste"},
            "sea_distance": {"distribution": "triangular", "minimum": 1.0, "mode": 1.1, "maximum": 1.2,
                             "note": "relative to S = sum(tkm_sea_per_kg * amount) of the recipe; sea transport = S * sea_distance * waste"},
        }

        # transport factor per mode: calibrated on the baseline exchange where there is one (reproduces the database exactly),
        # analytic mean of the waste distribution otherwise (only possible for modes used by reference ingredients alone)
        mode = {}
        for is_road in (True, False):
            tkm_name = "tkm_road_per_kg" if is_road else "tkm_sea_per_kg"
            for is_cooled in (False, True):
                cols_mode = [c for c in self.columns if c["cooled"] == is_cooled]
                tkm_any = sum(c[tkm_name] for c in cols_mode)
                if tkm_any <= 0:
                    continue
                tkm_base = sum(c[tkm_name] * c["amount_baseline"] for c in cols_mode)
                tag = self.transport_tag(is_road, is_cooled)
                recorded = sum(e["amount"] for e in self.baseline_exchanges if e["group"] == "transport" and e["tag"] == tag)
                analytic = (1.0 if is_road else 1.1) * wmean
                if tkm_base > 0 and recorded > 0:
                    coef, source = recorded / tkm_base, "baseline exchange"
                else:
                    coef, source = analytic, "analytic"
                activity = self.get_transport_activity(eidb, is_road, is_cooled)
                mode[(is_road, is_cooled)] = {"coef": coef, "source": source, "analytic": analytic, "tag": tag,
                                              "tkm_base": tkm_base, "recorded": recorded,
                                              "key": self.activity_key(activity), "activity": activity.get("name")}

        terms = []
        nan = float("nan")

        def add_term(group, c, key, activity, location, coef, factor, per, tag=None, unc=None):
            row = {"group": group, "tag": tag,
                   "column": None if c is None else c["column"],
                   "ingredient": None if c is None else c["name"],
                   "origin": None if c is None else c["origin"],
                   "key_db": key[0] if key else None, "key_code": key[1] if key else None,
                   "activity": activity, "location": location,
                   "coef": float(coef), "per": per, "factor": factor,
                   "unc_type": nan, "unc_loc": nan, "unc_scale": nan, "unc_shape": nan, "unc_minimum": nan, "unc_maximum": nan}
            if unc:
                row.update({"unc_type": unc["uncertainty type"], "unc_loc": unc["loc"], "unc_scale": unc["scale"],
                            "unc_shape": unc["shape"], "unc_minimum": unc["minimum"], "unc_maximum": unc["maximum"]})
            terms.append(row)

        per_column = "kg of ingredient-origin"
        for c in self.columns:
            if c["ingredient_key"] is not None:
                add_term("ingredient", c, c["ingredient_key"], c["ingredient_activity"], c["ingredient_location"], w, "waste", per_column)
            for p in c["processing"]:
                add_term("processing", c, p["key"], p["name"], p["location"], w, "waste", per_column)
            for is_road, tkm in ((True, c["tkm_road_per_kg"]), (False, c["tkm_sea_per_kg"])):
                if tkm > 0:
                    m = mode[(is_road, c["cooled"])]
                    add_term("transport", c, m["key"], m["activity"], "GLO", m["coef"] * tkm,
                             "waste*road_distance" if is_road else "waste*sea_distance", per_column, tag=m["tag"])

        # constant rows (per kg of product): manufacturing, packaging, delivery - amounts and uncertainty as in the product activity
        factor_of = {"manufacturing": "waste", "packaging": "none", "delivery": "own"}
        for e in self.baseline_exchanges:
            if e["group"] in factor_of or e["group"] is None:
                add_term(e["group"] or "unlabelled", None, e["key"], e["name"], e["location"], e["amount"],
                         factor_of.get(e["group"], "unlabelled"), "kg of product", tag=e["tag"], unc=e)

        self.term_table = pd.DataFrame(terms)
        self.column_table = pd.DataFrame([
            {**{k: v for k, v in c.items() if k not in ("processing", "ingredient_key")},
             "key_db": c["ingredient_key"][0] if c["ingredient_key"] else None,
             "key_code": c["ingredient_key"][1] if c["ingredient_key"] else None,
             "processing": "; ".join(str(p["name"]) for p in c["processing"])}
            for c in self.columns
        ])
        self.term_check = self.check_terms(product, terms, mode, total)

        product.impact_terms = self.term_table
        product.impact_columns = self.column_table
        product.impact_factors = self.factors
        product.impact_term_check = self.term_check

    def check_terms(self, product, terms, mode, total) -> pd.DataFrame:
        """
        Compares the term table, evaluated at the baseline amounts, with the exchanges that were actually added to the baseline
        product activity (summed per group and activity), and checks the samples. Returns one row per comparison.
        status OK = consistent; anything else needs a look.
        """

        rows = []

        def row(group, activity, recorded, from_terms, rel, status):
            rows.append({"product_id": getattr(product, "id", None), "group": group, "activity": activity,
                         "recorded": recorded, "from_terms": from_terms, "rel_diff": rel, "status": status})

        recorded, rec_name = defaultdict(float), {}
        for e in self.baseline_exchanges:
            k = (e["group"] or "unlabelled", e["key"])
            recorded[k] += e["amount"]
            rec_name[k] = e["name"]

        base = {c["column"]: c["amount_baseline"] for c in self.columns}
        expected, exp_name, processing_raw = defaultdict(float), {}, defaultdict(float)
        for t in terms:
            k = (t["group"], (t["key_db"], t["key_code"]))
            exp_name[k] = t["activity"]
            if t["column"] is None:
                expected[k] += t["coef"]
                continue
            a = base[t["column"]]
            if a <= 0:
                continue                                            # reference columns: no baseline amount
            if t["group"] == "ingredient":
                expected[k] += self.round_sig(t["coef"] * a)        # one exchange per column, rounded in add_exchange
            elif t["group"] == "processing":
                processing_raw[k] += t["coef"] * a                  # one exchange per process, rounded after summing
            else:
                expected[k] += t["coef"] * a
        for k, v in processing_raw.items():
            expected[k] += self.round_sig(v)

        for k in sorted(set(recorded) | set(expected), key=str):
            rec, exp = recorded.get(k), expected.get(k)
            name = rec_name.get(k) or exp_name.get(k)
            if k[0] == "unlabelled":
                row(k[0], name, rec, exp, float("nan"), "UNLABELLED EXCHANGE")
            elif rec is None:
                row(k[0], name, rec, exp, float("nan"), "NO EXCHANGE")
            elif exp is None:
                row(k[0], name, rec, exp, float("nan"), "NO TERM")
            else:
                rel = (exp - rec) / rec if rec else float("nan")
                ok = abs(exp - rec) <= self.TERM_TOLERANCE * max(abs(rec), 1e-12) + 1e-15
                row(k[0], name, rec, exp, rel, "OK" if ok else "MISMATCH")

        # calibrated transport factor vs. what the waste distribution implies (detects wrong tkm / wrong cooled flags)
        for m in mode.values():
            if m["source"] == "baseline exchange":
                rel = m["coef"] / m["analytic"] - 1.0
                row("transport factor", m["activity"], m["coef"], m["analytic"], rel,
                    "OK" if abs(rel) <= self.TRANSPORT_TOLERANCE else "CHECK")
            else:
                row("transport factor", m["activity"], None, m["analytic"], float("nan"),
                    "ANALYTIC (reference only)" if m["tkm_base"] == 0 else "ANALYTIC (no baseline exchange)")

        # samples: every ingredient with a positive quantity needs a column, shares must sum to 1
        for name, tot in total.items():
            share_sum = sum(c["share"] for c in self.columns if c["name"] == name)
            if abs(share_sum - 1.0) > 1e-9:
                row("samples", name, None, share_sum, share_sum - 1.0, "SHARES")
        samples = getattr(product, "ingredients_quantified_uncertainty", None)
        if samples:
            _, missing = self.sample_column_amounts(samples, pd.DataFrame(self.columns))
            for name in missing:
                row("samples", name, None, None, float("nan"), "NO ORIGIN COLUMN")

        return pd.DataFrame(rows)
