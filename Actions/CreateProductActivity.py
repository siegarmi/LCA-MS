import numpy as np
import pandas as pd
import wurst.searching as ws
from bw2io.utils import activity_hash
import scipy.stats as stats
from typing import Tuple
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

    def create(self, idx, product):
        """
        Creates a product activity in the database based on the provided product information.
        """

        self.product_activity = {
            "classifications": [],
            "comment": f"This activity includes the manufacturing of the product {product.name} in {product.location_production} considering all ingredients and processing steps, packaging, and its delivery to a supermarket in {product.sales_country}.",
            "location": self.sales_country,
            "database": "meat_substitutes_new",
            "code": None,
            "categories": None,
            "name": f'{product.name}, number {idx}, at retailer',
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
            "name": f'{product.name}, number {idx}, at retailer',
            "unit": "kilogram",
            "location": self.sales_country,
            "database": "meat_substitutes_new"
        }
        self.product_activity["exchanges"].append(production_exchange)
    
    def add_exchange(self, exchange_activity, parameters):
        """
        Adds an exchange to the product activity based on the provided exchange activity and parameters.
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

        self.add_exchange(packaging_activity, parameters)

    def add_ingredient_exchange(self, ingredient_activity, amount):
        """
        Adds an exchange for a given ingredient activity and amount to the product activity, scaling the amount based on the waste parameters.
        """

        input_parameters = self.scale_amount_with_waste_parameters(amount)
        self.add_exchange(ingredient_activity, input_parameters)

    def add_processing_exchanges(self):
        """
        Adds exchanges for the processing activities of the product activity, scaling the amounts based on the waste parameters.
        """

        for processing_activity in self.processing_activities:
            input_parameters = self.scale_amount_with_waste_parameters(self.processing_amounts[processing_activity["name"]])

            self.add_exchange(processing_activity, input_parameters)
    
    def add_ingredient_transport_exchanges(self, eidb):
        """
        Adds exchanges for the transport of ingredients to the product activity based on the calculated transport ton-kilometers (tkm) for road and maritime transport,
        both cooled and uncooled transport are considered depending on the ingredient.
        """

        if sum(self.transport_tkm_road_uncooled) > 0:
            transport_activity = list(ws.get_many(eidb, 
                ws.contains("name","market group for transport, freight, lorry, diesel, unspecified"),
                ws.equals("location", "GLO")
            ))[0]
            transport_parameters = self.calculate_transport_parameters(is_road = True, is_cooled = False)
            self.add_exchange(transport_activity, transport_parameters)
        if sum(self.transport_tkm_road_cooled) > 0:
            transport_activity = list(ws.get_many(eidb, 
                ws.contains("name","market for transport, freight, lorry with reefer, diesel, cooling, fleet average"),
                ws.equals("location", "GLO")
            ))[0]
            transport_parameters = self.calculate_transport_parameters(is_road = True, is_cooled = True)
            self.add_exchange(transport_activity, transport_parameters)
        if sum(self.transport_tkm_maritime_uncooled) > 0:
            transport_activity = list(ws.get_many(eidb, 
                ws.contains("name","market for transport, freight, sea, container ship, heavy fuel oil"),
                ws.equals("location", "GLO")
            ))[0]
            transport_parameters = self.calculate_transport_parameters(is_road = False, is_cooled = False)
            self.add_exchange(transport_activity, transport_parameters)
        if sum(self.transport_tkm_maritime_cooled) > 0:
            transport_activity = list(ws.get_many(eidb, 
                ws.contains("name","market for transport, freight, sea, container ship with reefer, heavy fuel oil, cooling"),
                ws.equals("location", "GLO")
            ))[0]
            transport_parameters = self.calculate_transport_parameters(is_road = False, is_cooled = True)
            self.add_exchange(transport_activity, transport_parameters)
    
    def calculate_transport_parameters(self, is_road, is_cooled) -> dict:
        """
        Calculates the transport parameters for either road or maritime transport, considering whether the transport is cooled or uncooled.
        """
        
        np.random.seed(42)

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
            distribution_1 = np.random.triangular(sum(road_list) - sum(domestic_list),sum(road_list),sum(road_list) + sum(domestic_list),size=10000)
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
            distribution_1 = np.random.triangular(sum(maritime_list),sum(maritime_list) * 1.1,sum(maritime_list) * 1.2,size=10000)

        #create random numbers based on waste parameters (to scale reqiured amount of transported input materials)
        if self.waste_parameters["uncertainty type"] == 0: #fixed
            return transport_parameters
        elif self.waste_parameters["uncertainty type"] == 5: #triangular
            distribution_2 = np.random.triangular(self.waste_parameters["minimum"],self.waste_parameters["loc"],self.waste_parameters["maximum"],size=10000)
        else: #gamma
            distribution_2 = np.random.gamma(self.waste_parameters["shape"], self.waste_parameters["scale"], size=10000) + self.waste_parameters["loc"]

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
            self.add_exchange(sea_transport_activity,parameters)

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
            self.add_exchange(road_transport_activity,parameters)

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
                "loc": np.nan,
                "scale": np.nan,
                "shape": np.nan,
                "minimum": np.nan,
                "maximum": np.nan
            }