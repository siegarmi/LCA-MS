import pandas as pd
from Actions.CreateValueChains import CreateValueChains
from Actions.CreateProductActivity import CreateProductActivity
from Actions.LandandWaterInputAdjustments import LandandWaterInputAdjustments
import wurst.searching as ws
import numpy as np
from constructive_geometries import geomatcher
from bw2io.utils import activity_hash
import copy
from Actions.bw_base_set_up import check_if_act_is_agri
from typing import List, Tuple

class GenerateLocationSpecificActivities:

    def __init__(self, average_or_marginal):
        """
        Initialize the GenerateLocationSpecificActivities class.
        Parameters:
        - average_or_marginal: str, either "a" for average or "m" for marginal, to determine whether average or marginal suppliers are considered for oil crop market mixes.
        """
        
        self.data_inventory = pd.read_csv("Data/life_cycle_inventory/inventory_additional_information.csv", sep=None, engine="python", skiprows=1, header=0, usecols=[0,2,4,5,6])
        self.countries_weighted_distances = pd.read_csv("Data/distances/dist_cepii.csv", sep=None, engine="python", usecols=[0,2,3,4,7],encoding="utf-8-sig")
        self.sea_and_road_distances = pd.read_csv("Data/distances/CERDI_seadistance.csv", sep=None, engine="python", usecols=[0,2,4,5,6,7,8], encoding="utf-8-sig")
        self.oilcrops = ["Coconuts, dehusked", "Maize, dried", "Soybeans, dried", "Sunflower seed, dried", "Rapeseed, dried", "Crude palm oil"]
        self.FABIO_average_marginal = average_or_marginal
        self.track_changes = []
        self.agri_activities = []
        self.ValueChainCreator = CreateValueChains()
        self.ProductActivityCreator = CreateProductActivity()
        self.AdjustLandandWaterInputs = LandandWaterInputAdjustments(self)
        self.set_supplier_mode(average_or_marginal)

    def run(self, eidb, afdb, msdb, bio, ingredient, production_country) -> Tuple[dict, List[dict]]:
        """
        Main method to generate location-specific activities based on the available inventories in the databases:
        - eidb: ecoinvent database v.3.11
        - afdb: Agri-footprint database v.6.3
        - msdb: meat substitutes database (compiled invenotries for this reserach project)
        - bio: biosphere database (ecoinvent v.3.11)
        """

        self.road_transport_tkm_value_chain = []
        self.maritime_transport_tkm_value_chain = []

        self.iso_mapping(ingredient)

        ingredient_activity_name = self.find_process_data(ingredient["name"], element="activity_name")

        processing_activites = []
        additional_processes = self.data_inventory.loc[self.data_inventory["ingredient_name"].str.lower() == ingredient["name"].lower(), "additional_processes"].iloc[0]
        if isinstance(additional_processes, str):
            additional_processes = [p.strip() for p in additional_processes.split(";")]
            for process in additional_processes:
                processing_activity = self.get_activity(eidb, afdb, msdb, bio, process, production_country)
                processing_activites.append(processing_activity)

        ingredient_activity = self.get_activity(eidb, afdb, msdb, bio, ingredient_activity_name, ingredient["origin"])
        return ingredient_activity, processing_activites
    
    def set_supplier_mode(self, average_or_marginal):
        self.FABIO_average_marginal = average_or_marginal
        self.tag = "average" if average_or_marginal == "a" else "marginal"

    def _scenario_ok(self, act):
        # untagged activities (originals, and created ones that don't depend on the supplier mode) are shared;
        # tagged ones are only visible to the scenario that created them
        return act.get("supplier_scenario") in (None, self.tag)

    def iso_mapping(self,ingredient):
        """
        Map 3-letter ISO country codes to 2-letter ISO country codes using the provided mapping table.
        If the ingredient's origin is already a 2-letter code, it is left unchanged.
        """

        iso_map = dict(zip(self.countries_weighted_distances["iso_d3"].iloc[0:225], self.countries_weighted_distances["iso_d2"].iloc[0:225]))
        if len(ingredient["origin"]) == 2:
            return
        elif ingredient["origin"] in iso_map:
            ingredient["origin"] = iso_map[ingredient["origin"]]
        else:
            raise RuntimeError(f'Origin country code {ingredient["origin"]} not found in distance mapping.')

    def iso_mapping_reverse(self,ingredient):
        """
        Map 2-letter ISO country codes to 3-letter ISO country codes using the provided mapping table.
        If the ingredient's location is already a 3-letter code, it is returned unchanged.
        """

        iso_map = dict(zip(self.countries_weighted_distances["iso_d2"].iloc[0:225], self.countries_weighted_distances["iso_d3"].iloc[0:225]))
        if len(ingredient["location"]) == 3:
            return ingredient["location"]
        elif ingredient["location"] in iso_map:
            return iso_map[ingredient["location"]]
        else:
            raise RuntimeError(f'Origin country code {ingredient["location"]} not found in distance mapping.')

    def find_process_data(self,ingredient_name, element: str = None) -> dict:
        """
        Look up process info for a given ingredient_name.

        Parameters
        ----------
        ingredient_name : str
            Name of the ingredient to look up.
        element : str, optional
            Column name to return (e.g. "data_source" or "process_name").
            If None, return all available information as a dict.

        Returns
        -------
        dict | value | None
            - If element is None: dictionary with all matching info
            - If element is provided: only that value
            - None if no match is found
        """

        match = self.data_inventory.loc[self.data_inventory["ingredient_name"].str.lower() == ingredient_name.lower()]

        if match.empty:
            return None

        match = match.iloc[0]
 
        if element is None:
            return match.to_dict()
        elif element in self.data_inventory.columns:
            return match[element]
        else:
            raise ValueError(f"'{element}' is not a valid column name. Choose from: {list(self.data_inventory.columns)}")
    
    def get_activity(self, eidb, afdb, msdb, bio, name, location) -> dict:
        """
        Retrieve an activity by name and location, with a hierarchical search strategy:
        1. Look for an activity with the exact name and location. If found, return it.
        2. If not found, look for activities with the exact name but in other locations.
        If found, check if any of them have the geographical scope of a larger region containing the target location.
        If so, use that as a proxy and return it except for activities related to agriculture, water, and land use change which should be country-specific.
        3. If no suitable larger region activity is found, find the closest location with an activity with the same name based on the distance mapping,
        copy it, and adapt is inventory to match the target location. Return the newly created activity.
        """

       
        if "market mix" in name and "(NPK" not in name:
            if name == "Molasses, market mix, at regional storage":
                name_new = "Sugar beet molasses, "
            else:
                name_new = name.replace("proxy market mix", "market mix").replace("market mix, at regional storage", "")

            location_specific_activity = list(ws.get_many(eidb + afdb + msdb, 
                    ws.either(
                        ws.equals("name", f"{name_new}at storage"),
                        ws.equals("name", f"{name_new}at processing"),
                        ws.equals("name", f"{name_new}at plant"),
                        ws.equals("name", f"{name_new}at farm")
                    ),
                    ws.equals("location", location),
                    self._scenario_ok
                ))
            location_specific_activity_present = bool(location_specific_activity)

            if location_specific_activity_present:
                #print(f"{name_old} replaced by {name} because different product origins are already accounted for.")
                self.track_changes.append((f'{name} replaced by production activity because different product origins are already accounted for.', "Replacing market mix"))
        elif "market" in name and "(NPK" not in name and "to generic market" not in name:
            if "market group" in name:
                split_name = name.split("market group for")
            else:
                split_name = name.split("market for")
            location_specific_activity = list(ws.get_many(eidb + afdb + msdb, 
                ws.either(
                    ws.equals("name", f"market for{split_name[1]}"),
                    ws.equals("name", f"market group for{split_name[1]}")
                ),
                ws.equals("location", location),
                self._scenario_ok
            ))
            location_specific_activity_present = bool(location_specific_activity)
        else:
            location_specific_activity = list(ws.get_many(eidb + afdb + msdb, 
                ws.equals("name",name),
                ws.equals("location",location),
                self._scenario_ok
            ))
            location_specific_activity_present = bool(location_specific_activity)

        if location_specific_activity_present:
            #print(f'Process for {name} from {location} found in {location_specific_activity[0]["database"]} database.')
            if check_if_act_is_agri(location_specific_activity[0]) > 0 and (location_specific_activity[0].get("name"),location,"found location-specific activity") not in self.agri_activities:
                self.agri_activities.append((location_specific_activity[0].get("name"),location,"found location-specific activity"))
            return location_specific_activity[0]
        else:
            if "market mix" in name and "(NPK" not in name:
                if name == "Molasses, market mix, at regional storage":
                    name_new = "Sugar beet molasses, "
                else:
                    name_new = name.replace("proxy market mix", "market mix").replace("market mix, at regional storage", "")

                activities = list(ws.get_many(eidb + afdb + msdb, 
                    ws.either(
                        ws.equals("name", f"{name_new}at storage"),
                        ws.equals("name", f"{name_new}at processing"),
                        ws.equals("name", f"{name_new}at plant"),
                        ws.equals("name", f"{name_new}at farm")
                    ),
                    ws.exclude(ws.contains("comment", "Created based on activity for")),
                    ws.exclude(ws.contains("comment", "with the same name from the")),
                    ws.exclude(ws.contains("comment", "database to fill location gap for"))
                ))

                #print(f"{name_old} replaced by {name} because different product origins are already accounted for.")
                self.track_changes.append((f'{name} replaced by production activity because different product origins are already accounted for.', "Replacing market mix"))

            elif "market" in name and "(NPK" not in name and "to generic market" not in name:
                if "market group" in name:
                    split_name = name.split("market group for")
                else:
                    split_name = name.split("market for")
                activities = list(ws.get_many(eidb + afdb + msdb, 
                    ws.either(
                        ws.equals("name", f"market for{split_name[1]}"),
                        ws.equals("name", f"market group for{split_name[1]}")
                    ),
                    ws.exclude(ws.contains("comment", "Created based on activity for")),
                    ws.exclude(ws.contains("comment", "with the same name from the")),
                    ws.exclude(ws.contains("comment", "database to fill location gap for"))
                ))
                
            else:
                activities = list(ws.get_many(eidb + afdb + msdb, 
                    ws.equals("name",name),
                    ws.exclude(ws.contains("comment", "Created based on activity for")),
                    ws.exclude(ws.contains("comment", "with the same name from the")),
                    ws.exclude(ws.contains("comment", "database to fill location gap for"))
                ))

            activities_present = bool(activities)

            agri_activities_ecoinvent = [
                "almond production",
                "apple production",
                "aubergine production, open field",
                "barley grain production",
                "bell pepper production, open field",
                "cashew production",
                "chilli production",
                "cocoa bean production, sun-dried",
                "coriander production",
                "grass production, permanent grassland, organic, intensive",
                "lemon production",
                "mango production",
                "mint production",
                "millet production",
                "olive production",
                "onion production",
                "orange production, fresh grade",
                "peach production",
                "pomegranate production",
                "sugar beet production",
                "tea production, dried",
                "tomato production, processing grade, open field",
                "zucchini production, conventional, plain region",
            ]

            if not activities_present:
                raise RuntimeError(f"No process for {name} found in any database. Terminating.")
            else:
                larger_region_found = False
                if name not in agri_activities_ecoinvent and "land use change" not in name and "irrigation" not in name and "market for wastewater" not in name and "treatment of wastewater" not in name: #to make sure that agricultural activities as well as land use change and irrigation are country-specific
                    containing_regions = self.get_larger_regions(location)
                    larger_region_activity = self.check_for_larger_regions(activities, containing_regions)
                    larger_region_found = bool(larger_region_activity)
                if larger_region_found:
                    #print(f'Process for {name} not found in {location}, but found in larger region {larger_region_activity[0].get("location")}. Using that activity as proxy.')
                    self.track_changes.append((f'Process for {name} not found in {location}, but found in larger region {larger_region_activity[0].get("location")}. Using that activity as proxy.', "Using larger region"))
                    if check_if_act_is_agri(larger_region_activity[0]) > 0 and (larger_region_activity[0].get("name"),location,"used larger region activity") not in self.agri_activities:
                        self.agri_activities.append((larger_region_activity[0].get("name"),location,"used larger region activity"))
                    if "market for tap water" in name or "tap water production" in name:
                        modified_tap_water_supply = self.modify_location_of_tap_water_provisioning_activities(larger_region_activity[0], location, eidb, afdb, msdb, bio)
                        self.track_changes.append((f'Modified tap water supply based on regional supply so that water flows match geographical location of {location}.', "Modified tap water supply"))
                        return modified_tap_water_supply
                    return larger_region_activity[0]
                else:
                    closest_activity = self.find_closest_available_activity(activities, location)
                    if closest_activity is not None:
                        #print(f'Closest available location for {closest_activity.get("name")} is {closest_activity.get("location")}. Creating new activity for {location} based on that.')
                        self.track_changes.append((f'Closest available location for {closest_activity.get("name")} is {closest_activity.get("location")}. Created new activity for {location} based on that.', "Using closest location"))
                        created_activity = self.create_activity(closest_activity, location, eidb, afdb, msdb, bio)
                        if (check_if_act_is_agri(created_activity) > 0 and
                            (created_activity.get("name"),location,"created activity from closest location") not in self.agri_activities and
                            "grass" not in created_activity.get("name").lower() and
                            "irrigation" not in created_activity.get("name").lower() and
                            "calves" not in created_activity.get("name").lower() and
                            "dairy cows" not in created_activity.get("name").lower() and
                            "consumption egg" not in created_activity.get("name").lower() and
                            "heifers" not in created_activity.get("name").lower() and
                            "laying hen" not in created_activity.get("name").lower() and
                            "milk" not in created_activity.get("name").lower()):
                            self.agri_activities.append((created_activity.get("name"),location,"created activity from closest location"))
                            self.AdjustLandandWaterInputs.run(eidb, afdb, msdb, bio, created_activity)
                        return created_activity
                    else:
                        #print(f"No process for {name} found in suitable geographic region. Using process at location {activities[0].get('location')} as proxy.")
                        self.track_changes.append((f"No process proxy for {name} in {location} found in suitable geographic region. Using process at location {activities[0].get('location')} as proxy.", "No suitable region"))
                        return activities[0]

    def check_for_larger_regions(self, activities, containing_regions) -> List[dict]:
        """
        Identify if any of the activities are located in a larger region containing the target location.
        If so, return the most precise one (e.g., prefer RER over GLO).
        If not activity is found, return an empty list.
        """

        priority_mapping_dict = {loc: i for i, loc in enumerate(containing_regions)}

        matching = [
            activity for activity in activities
            if activity.get("location") in priority_mapping_dict
        ]

        if not matching:
            return []

        first_match = min(matching, key=lambda a: priority_mapping_dict[a["location"]])
        return [first_match]

    def get_larger_regions(self, location) -> List[str]:
        """
        Get a list of larger regions containing the target location, ordered from most precise to least precise (e.g., country -> continent -> global).
        Add RoW at the end if activity is available.
        """

        geo = geomatcher.Geomatcher()
        containing_regions = geo.within(location,biggest_first=False)
        containing_regions_no_tuples = []

        for loc in containing_regions:
            if isinstance(loc, tuple):
                containing_regions_no_tuples.append(loc[1])
            else:
                containing_regions_no_tuples.append(loc)
        
        if containing_regions_no_tuples:
            containing_regions_no_tuples.insert(-1, "RoW")

        return containing_regions_no_tuples

    def modify_location_of_tap_water_provisioning_activities(self, activity, location, eidb, afdb, msdb, bio) -> dict:
        """
        Adapt tap water provisioning activities from larger containing regions to the target location by the following steps:
        1. Create a copy of the activity and change the location to the target location
        2. Append the new activity to the database to make it available for the construction of upstream activities
        3. Adapt the exchanges of the new activity to match the new location
        """

        location_larger_region_activity = activity.get("location")
        db_larger_region_activity = activity.get("database")
        new_activity = copy.deepcopy(activity)
        new_activity["location"] = location
        new_activity["database"] = "meat_substitutes_new"
        new_activity["comment"] = f"Created based on activity for {location_larger_region_activity} with the same name from the {db_larger_region_activity} database to get proper location for tap water supply in {location}."
        new_activity["code"] = activity_hash(new_activity)
        msdb.append(new_activity)

        for exc in ws.production(new_activity):
            exc["location"] = location
        for exc in ws.technosphere(new_activity):
            exc_name = exc.get("name")
            new_input_activity = self.get_activity(eidb, afdb, msdb, bio, exc_name, location)
            if new_input_activity:
                exc["location"] = new_input_activity.get("location")
                exc["database"] = new_input_activity.get("database")
                exc["input"] = (new_input_activity.get("database"), new_input_activity.get("code"))
            else:
                raise RuntimeError(f"Could not find suitable activity for {exc_name} in {location} while creating new activity for {new_activity['name']}.")
        return new_activity

    def find_closest_available_activity(self, activities, location) -> dict:
        """
        Identify the geographically closest location with an activity having the targeted name and return it.
        If no activity is found, return None.
        """

        distances = []

        for activity in activities:
            activity_location = activity.get("location")
            distance_row = self.countries_weighted_distances[
                (self.countries_weighted_distances["iso_d2"] == location) &
                (self.countries_weighted_distances["iso_o2"] == activity_location)
            ]
            if not distance_row.empty:
                val = distance_row["distwces"].iloc[0]
                dist = val if not pd.isna(val) else distance_row["dist"].iloc[0] #use population-density weighted distance if available; else fallback to simple distance between largest cities
                if type(dist) == str:
                    raise RuntimeError(f"Distance value '{dist}' between {location} and {activity_location} is not numeric.")
                distances.append((activity, dist))

        if not distances:
            return None
        
        return min(distances, key=lambda x: x[1])[0]

    def create_activity(self, closest_activity, location, eidb, afdb, msdb, bio) -> dict:
        """
        Create a new activity for the target location based on the closest available activity by the following steps:
        1. Create a copy of the closest activity and change the location to the target location
        2. Append the new activity to the database to make it available for the construction of upstream activities
        3. Adapt the exchanges of the new activity to match the new location by finding suitable activities for the inputs in the new location and updating the exchange input and location accordingly
        """

        location_closest_activity = closest_activity.get("location")
        db_closest_activity = closest_activity.get("database")
        new_activity = copy.deepcopy(closest_activity)
        new_activity["location"] = location
        new_activity["database"] = "meat_substitutes_new"
        new_activity["comment"] = f"Created based on activity for {location_closest_activity} with the same name from the {db_closest_activity} database to fill location gap for {location}."

        msdb.append(new_activity) #append activity to msdb to prevent duplicates in recursive construction of upstream activities

        for exc in ws.production(new_activity):
            exc["location"] = location
        depends = False
        for exc in ws.technosphere(new_activity):
            exc_name = exc.get("name")
            if "market mix, at regional storage" in exc_name and any(oilcrop in exc_name for oilcrop in self.oilcrops) and "flour" not in new_activity["name"]:
                new_input_activity = self.get_oil_crop_market_mixes(exc_name, eidb, afdb, msdb, bio, location)
                exc["name"] = new_input_activity.get("name")
                exc["product"] = new_input_activity.get("reference product")
            elif "market for grass seed, Swiss integrated production, for sowing" in exc_name:
                new_input_activity = self.get_activity(eidb, afdb, msdb, bio, "market for grass seed, Swiss integrated production, at farm", "GLO")
            elif "market for wheat seed, Swiss integrated production, for sowing" in exc_name:
                new_input_activity = self.get_activity(eidb, afdb, msdb, bio, "market for wheat seed, for sowing", "GLO")
            else:
                #print("Exc_name: " + exc_name)
                new_input_activity = self.get_activity(eidb, afdb, msdb, bio, exc_name, location)
            
            if new_input_activity:
                if new_input_activity.get("supplier_scenario"):
                    depends = True
                exc["location"] = new_input_activity.get("location")
                exc["database"] = new_input_activity.get("database")
                exc["input"] = (new_input_activity.get("database"), new_input_activity.get("code"))
                if db_closest_activity == "meat_substitutes_new" and ("market for transport, freight, lorry, unspecified" in exc_name or "market for transport, freight, lorry with reefer, diesel, cooling, fleet average" in exc_name) and exc.get("uncertainty type") == 5: #adapt domestic transport distances to new location
                    distance_previous_country = self.ProductActivityCreator.internal_distance(location_closest_activity)
                    distance = self.ProductActivityCreator.internal_distance(location)
                    exc["amount"] = exc.get("amount") / distance_previous_country * distance
                    exc["loc"] = exc.get("loc") / distance_previous_country * distance
                    exc["minimum"] = 0
                    exc["maximum"] = exc.get("maximum") / distance_previous_country * distance
            else:
                raise RuntimeError(f"Could not find suitable activity for {exc_name} in {location} while creating new activity for {new_activity['name']}.")
        if depends:
            new_activity["supplier_scenario"] = self.tag
            new_activity["code"] = activity_hash(new_activity) + ("" if self.tag == "average" else f"_{self.tag}")
        else:
            new_activity["code"] = activity_hash(new_activity)
        
        return new_activity
    
    def get_oil_crop_market_mixes(self, exc_name, eidb, afdb, msdb, bio, location) -> dict:
        """
        Find or create location-specific market mix activities for oil crops based on the suppliers identified in the FABIO database.
        """

        names_lca = self.oilcrops
        names_FABIO = ["Coconuts, Incl Copra", "Maize and products", "Soyabeans", "Sunflower seed", "Rape and Mustardseed", "Palm Oil"]

        name_mapping = dict(zip(names_lca, names_FABIO))
        for key, value in name_mapping.items():
            if key in exc_name:
                fabio_name = value
                lca_name = key
                break

        location_specific_activity = list(ws.get_many(eidb + afdb + msdb, 
            ws.contains("name",f'{lca_name}, market mix'),
            ws.equals("location", location),
            ws.contains("comment", "New market activity created for the supply of oil crops"),
            self._scenario_ok
        ))
        location_specific_activity_present = bool(location_specific_activity)

        if location_specific_activity_present:
            #print(f'Process for {f"{lca_name}, market mix"} from {location} found in {location_specific_activity[0]["database"]} database.')
            return location_specific_activity[0]
        else:
            created_activity = self.create_oil_crop_market_mixes(lca_name, fabio_name, eidb, afdb, msdb, bio, location)
            return created_activity

    def create_oil_crop_market_mixes(self, lca_name, fabio_name, eidb, afdb, msdb, bio, location) -> dict:
        """
        Create a new market mix activity for the supply of oil crops to the target location based on the following steps:
        1. Create market mix activity
        2. Identify the suppliers of the oil crop and their supply shares to the target location based on the FABIO database (using either average or marginal suppliers)
        3. Calculate the transport distances from the supplier locations to the target location
        4. Add suitable activities for the suppliers and the transport to the market mix, adapting the amounts of the transport exchanges based on the calculated distances
        """
        
        self.track_changes.append((f'Created new market mix for {lca_name} in {location} based on the FABIO database.', "Creating oil crop market mix"))

        market_activity = {
            "classifications": [],
            "comment": f"New market activity created for the supply of oil crops to {location} based on the FABIO database.",
            "location": location,
            "database": "meat_substitutes_new",
            "code": None,
            "categories": None,
            "name": f'{lca_name}, market mix',
            "reference product": f'{lca_name}',
            "unit": "kilogram",
            "exchanges": [],
            "supplier_scenario": self.tag
        }

        msdb.append(market_activity)
        market_activity["code"] = activity_hash(market_activity) + ("" if self.tag == "average" else f"_{self.tag}")

        location_iso3 = self.iso_mapping_reverse(market_activity)

        production_exchange = {
            "amount": 1,
            "uncertainty type": 0,
            "loc": 1,
            "type": "production",
            "production volume": None,
            "product": f'{lca_name}',
            "name": f'{lca_name}, market mix',
            "unit": "kilogram",
            "location": location,
            "database": "meat_substitutes_new"
        }
        market_activity["exchanges"].append(production_exchange)

        if self.FABIO_average_marginal == "a":
            oilcrops_by_origin = self.ValueChainCreator.get_average_market_oilcrops(lca_name,fabio_name,location_iso3)
        else:
            oilcrops_by_origin = self.ValueChainCreator.get_marginal_supplier_oilcrops(lca_name,fabio_name,location_iso3)
        
        road_transport = []
        sea_transport = []
        domestic_transport = []

        for oilcrop in oilcrops_by_origin:
            self.iso_mapping(oilcrop)

            if lca_name == "Coconuts, dehusked" or lca_name == "Crude palm oil":
                supplying_activity = self.get_activity(eidb, afdb, msdb, bio, f'{lca_name}, at processing', oilcrop["origin"])
            else:
                supplying_activity = self.get_activity(eidb, afdb, msdb, bio, f'{lca_name}, at storage', oilcrop["origin"])

            exchange = {
                "amount": oilcrop["amount"],
                "uncertainty type": 0,
                "loc": oilcrop["amount"],
                "type": "technosphere",
                "production volume": None,
                "product": supplying_activity.get("reference product"),
                "name": supplying_activity.get("name"),
                "unit": supplying_activity.get("unit"),
                "location": oilcrop["origin"],
                "database": supplying_activity.get("database"),
                "input": (supplying_activity.get("database"), supplying_activity.get("code")),
                "output": (market_activity.get("database"), market_activity.get("code"))
            }

            market_activity["exchanges"].append(exchange)

            road_transport_tkm, sea_transport_tkm, domestic_transport_tkm = self.ProductActivityCreator.calculate_transport_tkms(oilcrop["amount"], oilcrop["origin"], location)
            road_transport.append(road_transport_tkm)
            sea_transport.append(sea_transport_tkm)
            domestic_transport.append(domestic_transport_tkm)

        if sum(road_transport) > 0:
            road_transport_exchange = self.create_transport_exchange(eidb, road_transport, domestic_transport, market_activity, "road")
            market_activity["exchanges"].append(road_transport_exchange)
        if sum(sea_transport) > 0:
            sea_transport_exchange = self.create_transport_exchange(eidb, sea_transport, domestic_transport, market_activity, "sea")
            market_activity["exchanges"].append(sea_transport_exchange)

        
        return market_activity
    
    def create_transport_exchange(self, eidb, transport_distances, domestic_transport_distances, market_activity, type) -> dict:
        """
        Create a transport exchange based on input transport distances. Return the created exchange.
        """

        if type == "road":
            transport_activity = list(ws.get_many(eidb, 
                ws.contains("name","market group for transport, freight, lorry, diesel, unspecified"),
                ws.equals("location", "GLO")
            ))[0]
            amount = sum(transport_distances)
            min = sum(transport_distances) - sum(domestic_transport_distances)
            max = sum(transport_distances) + sum(domestic_transport_distances)
        else:
            transport_activity = list(ws.get_many(eidb, 
                ws.contains("name","market for transport, freight, sea, container ship, heavy fuel oil"),
                ws.equals("location", "GLO")
            ))[0]
            amount = sum(transport_distances) * 1.1
            min = sum(transport_distances)
            max = sum(transport_distances) * 1.2
        
        exchange = {
                "amount": amount,
                "uncertainty type": 5,
                "loc": amount,
                "scale": np.nan,
                "shape": np.nan,
                "minimum": min,
                "maximum": max,
                "type": "technosphere",
                "production volume": None,
                "product": transport_activity.get("reference product"),
                "name": transport_activity.get("name"),
                "unit": transport_activity.get("unit"),
                "location": "GLO",
                "database": transport_activity.get("database"),
                "input": (transport_activity.get("database"), transport_activity.get("code")),
                "output": (market_activity.get("database"), market_activity.get("code"))
            }
    
        return exchange