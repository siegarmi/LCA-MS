import pandas as pd
import numpy as np
import wurst.searching as ws
import numbers
from constructive_geometries import geomatcher
import copy
from bw2io.utils import activity_hash
from typing import Tuple
from Actions.uncertainty_utils import scale_exchange, set_exchange_amount

class LandandWaterInputAdjustments:

    def __init__(self, activity_generator):
        """
        Initialize the LandandWaterInputAdjustments class by loading all necessary datasets and preparing them for use in the adjustments of land and water inputs in the activities.
        """        


        self.activity_generator = activity_generator
        self.water_use = pd.read_csv("Data/land_and_water_use/water_use_pfister_2014.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.water_use.columns = self.water_use.columns.str.strip()
        self.water_use = self.water_use.apply(
            lambda col: col.str.strip() if col.dtype == "object" else col       #strip spaces from strings
        )
        self.yields = pd.read_csv("Data/land_and_water_use/FAOSTAT_crop_yield_22-24.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.crop_type_faostat = pd.read_csv("Data/land_and_water_use/crop_type_FAOSTAT.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.crop_area_now = pd.read_csv("Data/land_and_water_use/FAOSTAT_crop_area_22-24.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.crop_area_past = pd.read_csv("Data/land_and_water_use/FAOSTAT_crop_area_02-04.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.land_use_now = pd.read_csv("Data/land_and_water_use/FAOSTAT_land_use_22-24.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.land_use_past = pd.read_csv("Data/land_and_water_use/FAOSTAT_land_use_02-04.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.country = pd.read_csv("Data/regionalization_setup/Country.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.country["Country"] = self.country["Country"].str.replace(" (the)", "", regex=False)
        self.countries_weighted_distances = pd.read_csv("Data/distances/dist_cepii.csv", sep=None, engine="python", usecols=[0,2,3,4,7],encoding="utf-8-sig")
        self.npp_values = pd.read_csv("Data/land_and_water_use/NPP_values.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.carbon_stock_grassland = pd.read_csv("Data/land_and_water_use/carbon_stock_grassland.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.carbon_stock_forest = pd.read_csv("Data/land_and_water_use/carbon_stock_forest.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.carbon_stock_dom = pd.read_csv("Data/land_and_water_use/carbon_stock_dom.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.carbon_stock_perennial = pd.read_csv("Data/land_and_water_use/carbon_stock_perennial.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.carbon_stock_sugar_cane = pd.read_csv("Data/land_and_water_use/carbon_stock_sugar_cane.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.climate_zones_by_country = pd.read_csv("Data/land_and_water_use/fraction_climate_zones.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.SOC_stock_by_country = pd.read_csv("Data/land_and_water_use/soil_organic_carbon.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.cropland_SOC_stock_change_factors = pd.read_csv("Data/land_and_water_use/cropland_stock_change_factors.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.peat_emissions_CO2 = pd.read_csv("Data/land_and_water_use/peat_emissions_CO2.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.peat_emissions_CH4 = pd.read_csv("Data/land_and_water_use/peat_emissions_CH4.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.peat_emissions_N2O = pd.read_csv("Data/land_and_water_use/peat_emissions_N2O.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.peat_land_area = pd.read_csv("Data/land_and_water_use/peat_land_area.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.share_irrigation_methods = pd.read_csv("Data/land_and_water_use/share_irrigation_method.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.irrigation_water_origin = pd.read_csv("Data/land_and_water_use/irrigation_water_origin.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.name_matching = pd.read_csv("Data/land_and_water_use/name_matching.csv", sep=None, engine="python", encoding="utf-8-sig")

        self.add_iso2(self.yields)
        self.add_iso2(self.crop_area_now)
        self.add_iso2(self.crop_area_past)
        self.add_iso2(self.land_use_now)
        self.add_iso2(self.land_use_past)
        self.iso_mapping(self.water_use)

    def iso_mapping(self,df):
        """
        Add ISO2 codes to the water use dataset based on the mapping of ISO3 to ISO2 codes.
        """

        iso_map = dict(zip(self.countries_weighted_distances["iso_d3"].iloc[0:225], self.countries_weighted_distances["iso_d2"].iloc[0:225]))
        df["ISO2"] = df["ISO3"].map(iso_map)

    def add_iso2(self, df):
        """
        Add missing ISO2 codes to the datasets based on the mapping of country names to ISO2 codes.
        """

        country_names = ['Ascension, Saint Helena and Tristan da Cunha',
                        'British Virgin Islands',
                        'Channel Islands',
                        'China, Hong Kong SAR',
                        'China, mainland',
                        'China, Taiwan Province of',
                        "Democratic People's Republic of Korea",
                        'Democratic Republic of the Congo',
                        'Falkland Islands (Malvinas)',
                        'Namibia',
                        'Netherlands (Kingdom of the)',
                        'Netherlands Antilles (former)',
                        'North Macedonia',
                        'Palestine',
                        'Republic of Korea',
                        'Republic of Moldova',
                        'Serbia and Montenegro',
                        'Sudan (former)',
                        'Türkiye',
                        'United Republic of Tanzania',
                        'United States Virgin Islands',
                        'Wallis and Futuna Islands']
        country_iso2 = ['SH', 'VG', 'JE', 'HK', 'CN', 'TW', 'KP', 'CD', 'FK', 'NA', 'NL', 'AN', 'MK', 'PS', 'KR', 'MD', 'RS', 'SD', 'TR', 'TZ', 'VI', 'WF']

        # Create lookup dictionary
        iso_lookup = dict(zip(self.country["Country"], self.country["ISO2"]))
        iso_lookup_rest = dict(zip(country_names, country_iso2))

        # Map ISO2 codes
        df["ISO2"] = df["Area"].map(iso_lookup)
        df["ISO2"] = df["ISO2"].fillna(
            df["Area"].map(iso_lookup_rest)
        )

    def run(self, eidb, afdb, msdb, bio, act):
        """
        Run the adjustments of land and water inputs for the given activity by determining the appropriate adjustments based on the database and name of the activity and applying them accordingly.
        """

        if "ecoinvent" in act.get("database") or "meat_substitutes" in act.get("database") and "at farm" not in act.get("name") and "at orchard" not in act.get("name"): #to exclude activities converted from the agrifootprint database and stored in msdb
            self.adjust_ecoinvent_dataset(eidb, afdb, msdb, bio, act)
        elif "agrifootprint" in act.get("database") or "meat_substitutes" in act.get("database") and ("at farm" in act.get("name") or "at orchard" in act.get("name")):
            self.adjust_agrifootprint_dataset(eidb, afdb, msdb, bio, act)
        else:
            raise NotImplementedError("Database not supported for land and water input adjustments.")
    
    def adjust_ecoinvent_dataset(self, eidb, afdb, msdb, bio, act):
        """
        Adjust the land and water inputs for the given activity from the ecoinvent database or the compiled datasets in the meat substitute database by calculating the appropriate
        land use area, land use change area, irrigation volume, and irrigation method shares based on the location and type of crop and modifying the exchanges in the activity accordingly.
        """

        crop_type_lookup = dict(zip(self.name_matching["name activity"], self.name_matching["crop type"]))
        crop_type = crop_type_lookup[act.get("name")]
        lu_area = self.get_land_use_area(act)
        luc_area = self.get_land_use_change_area(act)
        irrigation_volume, irrigation_efficiency, irrigation_method_shares = self.get_irrigation_volume_and_methods(act)

        if np.isnan(lu_area) or lu_area <= 0:
            print(f'WARNING!!! Land use area for {act.get("name")} in {act.get("location")} is not available or zero.')

        transformation_value = None
        for exc in list(act.get("exchanges")):
            if "market for land use change" in exc.get("name", "") or "market group for land use change" in exc.get("name", ""):
                act.get("exchanges").remove(exc) #remove existing market for land use change, if present (new one with the correct values are created below)
            if "market for irrigation" in exc.get("name", "") or "market group for irrigation" in exc.get("name", ""):
                act.get("exchanges").remove(exc) #remove existing market for irrigation, if present (new ones with the correct values are created below)
            if "Transformation" in exc.get("name", ""):
                if crop_type == "annual crop":
                    transformation_value = exc.get("amount")
                    exc["amount"] = lu_area
                    exc["loc"] = np.log(lu_area)
                else:
                    exc["amount"] = lu_area / 20 #20 because a life time of 20 years is assumed for perennial crops
                    exc["loc"] = np.log(lu_area / 20)
                exc["uncertainty type"] = 2 #change to lognormal distribution
                exc["scale"] = 0.003225 # based on pedigree: reliability = 3, completeness = 2, temporal correlation = 1, geographical correlation = 1, further technological correlation = 2
                exc["minimum"] = np.nan #remove former values in case a different distribution was used in the original dataset
                exc["maximum"] = np.nan #remove former values in case a different distribution was used in the original dataset
                exc["shape"] = np.nan #remove former values in case a different distribution was used in the original dataset
            if "Water" in exc.get("name", "") and "biosphere" == exc.get("type", ""):
                act.get("exchanges").remove(exc) #remove existing water emissions (new ones with the correct values are created below)
        occupation_exchange_counter = 0
        for exc in list(act.get("exchanges")):
            if "Occupation" in exc.get("name", "") and occupation_exchange_counter == 0:
                occupation_value = exc.get("amount")
                if np.isnan(occupation_value) or occupation_value <= 0:
                    print(f'WARNING!!! Occupation value for {act.get("name")} in {act.get("location")} is not available or zero.')
                if crop_type == "annual crop":
                    if transformation_value and occupation_value and transformation_value != 0 and not np.isnan(transformation_value) and not np.isnan(occupation_value) and occupation_value != 0:
                        ratio_occupation_to_transformation = occupation_value / transformation_value #ratio is the share of the year marking the duration from harvest of previous crop to harvest of main crop
                    else:
                        print(f'ratio_occupation_to_transformation could not be calculated due to missing or zero values. Actiity: {act.get("name")}, location: {act.get("location")}. Setting it to 1.')
                        ratio_occupation_to_transformation = 1
                    exc["amount"] = lu_area * ratio_occupation_to_transformation    #adjusting occupation by accounting for the duration from harvest date of previous crop to harvest date of main crop as done in ecoinvent using the ratio occupation to transformation from the existing dataset
                    exc["loc"] = np.log(lu_area * ratio_occupation_to_transformation)
                else:
                    exc["amount"] = lu_area
                    exc["loc"] = np.log(lu_area)
                exc["uncertainty type"] = 2 #change to lognormal distribution
                exc["scale"] = 0.003225 # based on pedigree: reliability = 3, completeness = 2, temporal correlation = 1, geographical correlation = 1, further technological correlation = 2
                exc["minimum"] = np.nan #remove former values in case a triangular or uniform distribution was used in the original dataset
                exc["maximum"] = np.nan #remove former values in case a triangular or uniform distribution was used in the original dataset
                exc["shape"] = np.nan #remove former values in case a different distribution was used in the original dataset
                occupation_exchange_counter += 1
            elif "Occupation" in exc.get("name", "") and occupation_exchange_counter > 0: #if there are multiple occupation exchanges in existing activity, only one is considered --> multiple could be present from previous regionalization step; not aware of multiple occupation exchanges in original datasets
                print("Additional occupation exchange removed")
                act.get("exchanges").remove(exc)
            
        if luc_area > 0:
            #print(act["name"] + " " + act["location"])
            luc_market_act = self.get_land_use_change_market_activity(eidb, afdb, msdb, bio, act, crop_type)
            self.append_land_use_change_exchange(act, luc_market_act, luc_area)
        if irrigation_volume > 0:
            self.append_water_emission_flows(bio, act, irrigation_volume, irrigation_efficiency)
            irrigation_act = self.get_irrigation_market_activity(act, eidb, afdb, msdb, bio, irrigation_method_shares)
            self.append_irrigation_market_activity(act, irrigation_act, irrigation_volume)

    def adjust_agrifootprint_dataset(self, eidb, afdb, msdb, bio, act):
        """
        Adjust the land and water inputs for the given activity from the agrifootprint database by removing existing exchanges related to land use change emission, irrigation, land transformation, and land occupation
        and adding new ones using land use area, land use change area, irrigation volume, and irrigation method shares based on the location and type of crop following the ecoinvent approach.
        The production exchange is also adjusted to normalize all exchanges to 1 kg output (not the case by default for agrifootprint datasets).
        """

        crop_type_lookup = dict(zip(self.name_matching["name activity"], self.name_matching["crop type"]))
        crop_type = crop_type_lookup[act.get("name")]
        lu_area = self.get_land_use_area(act)
        luc_area = self.get_land_use_change_area(act)
        irrigation_volume, irrigation_efficiency, irrigation_method_shares = self.get_irrigation_volume_and_methods(act)

        if np.isnan(lu_area) or lu_area <= 0:
            print(f'WARNING!!! Land use area for {act.get("name")} in {act.get("location")} is not available or zero.')

        production_exchange = [exc for exc in act.get("exchanges") if exc.get("type", "") == "production"][0]
        yield_old = production_exchange.get("amount")

        for exc in list(act.get("exchanges")):
            if "Transformation" in exc.get("name", ""):
                act.get("exchanges").remove(exc) #remove existing land transformations. They are added in form of the ecoinvent market for land use change and the annual land transformation echanges below
            elif "Water" in exc.get("name", "") and "biosphere" == exc.get("type", ""):
                act.get("exchanges").remove(exc) #remove existing water emissions (new ones with the correct values are created below using market for irrigation and ignoring rain water)
            elif "Carbon dioxide, from soil or biomass stock" in exc.get("name", ""):
                act.get("exchanges").remove(exc) #remove existing CO2 emissions from land use change and peat oxidation (new ones with the correct values are created in the market for land use change activity)
            elif "Methane, from soil or biomass stock" in exc.get("name", ""):
                act.get("exchanges").remove(exc) #remove existing CH4 emissions from peat oxidation (new ones with the correct values are created in the market for land use change activity)
            elif "Dinitrogen monoxide" in exc.get("name", "") and ('air', 'non-urban air or from high stacks') == exc.get("categories", ""):
                act.get("exchanges").remove(exc) #remove existing N2O emissions from land use change and peat oxidation (new ones with the correct values are created in the market for land use change activity)
            elif "Occupation" in exc.get("name", ""): #vegetation period of crop could not be considered in agrifootprint datasets due to a lack of information
                exc["amount"] = lu_area
                exc["loc"] = lu_area
            else:
                exc["amount"] = exc["amount"] / yield_old   #normalize all exchanges to 1 kg output
                exc["loc"] = exc["loc"] / yield_old
        
        if irrigation_volume > 0 and crop_type == "perennial crop":
            transformation_act_name = 'permanent crop, irrigated'
            annual_transformation_area = lu_area / 20 #20 because usually a life time of 20 years is assumed for perennial crops
        elif crop_type == "perennial crop":
            transformation_act_name = 'permanent crop'
            annual_transformation_area = lu_area / 20 #20 because usually a life time of 20 years is assumed for perennial crops
        else:
            transformation_act_name = 'arable land, unspecified use'
            annual_transformation_area = lu_area
        
        transformation_acts = list(ws.get_many(bio, 
            ws.either(
                ws.equals("name",f'Transformation, from {transformation_act_name}'),
                ws.equals("name",f'Transformation, to {transformation_act_name}')
            ),
            ws.equals("categories", ('natural resource', 'land'))
        ))

        for transformation_act in transformation_acts: # add exchanges for annual land transformations from annual to annual or from perennial to perennial crops as done in ecoinvent
            land_transformation_exchange = {
                "amount": annual_transformation_area,
                "uncertainty type": 0,
                "loc": annual_transformation_area,
                "scale": np.nan,
                "shape": np.nan,
                "minimum": np.nan,
                "maximum": np.nan,
                "type": "biosphere",
                "production volume": None,
                "name": transformation_act.get("name"),
                "unit": transformation_act.get("unit"),
                "categories": transformation_act.get("categories"),
                "database": transformation_act.get("database"),
                "input": (transformation_act.get("database"), transformation_act.get("code")),
                "output": (act.get("database"), act.get("code"))
            }
            act["exchanges"].append(land_transformation_exchange)
            
        if luc_area > 0:
            #print(act["name"] + " " + act["location"])
            luc_market_act = self.get_land_use_change_market_activity(eidb, afdb, msdb, bio, act, crop_type)
            self.append_land_use_change_exchange(act, luc_market_act, luc_area)
        if irrigation_volume > 0:
            self.append_water_emission_flows(bio, act, irrigation_volume, irrigation_efficiency)
            irrigation_act = self.get_irrigation_market_activity(act, eidb, afdb, msdb, bio, irrigation_method_shares)
            self.append_irrigation_market_activity(act, irrigation_act, irrigation_volume)
    
    def get_land_use_area(self, act) -> float:
        """
        Calculate land use area based on yield data.
        If yield data for the specific crop and location is not available, the yield from the closest available location is used to calculate the land use area, and a warning is printed.
        """

        name_lookup = dict(zip(self.name_matching["name activity"], self.name_matching["name faostat"]))
        name = name_lookup[act.get("name")]
        location = act.get("location")
        crop_yield = self.yields.loc[(self.yields["ISO2"] == location) & (self.yields["Item"] == name),"Value"].mean()
        if np.isnan(crop_yield) or crop_yield == 0:
            available_crop_yields_list = list(set(self.yields.loc[self.yields["Item"] == name,"ISO2"]))
            closest_location = self.find_closest_available_location(available_crop_yields_list, location)
            crop_yield = self.yields.loc[(self.yields["ISO2"] == closest_location) & (self.yields["Item"] == name),"Value"].mean()
            print(f'No yield found for {name} in {location}. Setting yield to {crop_yield} based on value from closest available location {closest_location}.')

        lu_area = 10000 / crop_yield # m2 / kg

        return lu_area

    def get_land_use_change_area(self, act) -> float:
        """
        Calculate land use change area based on yield and crop area change over the past 20 years.
        If yield or crop area data for the specific crop and location is not available, the land use change area is set to 0 and a warning is printed.
        """

        name_lookup = dict(zip(self.name_matching["name activity"], self.name_matching["name faostat"]))
        name = name_lookup[act.get("name")]
        location = act.get("location")
        if name not in list(self.yields["Item"]):
            print(name + " " + location + " not found in yields dataset.")
        crop_yield = self.yields.loc[(self.yields["ISO2"] == location) & (self.yields["Item"] == name),"Value"].mean()
        crop_area_now = self.crop_area_now.loc[(self.crop_area_now["ISO2"] == location) & (self.crop_area_now["Item"] == name),"Value"].mean()
        crop_area_past = self.crop_area_past.loc[(self.crop_area_past["ISO2"] == location) & (self.crop_area_past["Item"] == name),"Value"].mean()
        if np.isnan(crop_yield) or crop_yield == 0 or np.isnan(crop_area_now):
            print(name + " " + location + " not found in yields or crop area dataset or yield is 0. Setting land use change area to 0.")
            luc_area = 0
        elif np.isnan(crop_area_past):
            luc_area = (crop_area_now - 0) / crop_area_now * 1 / crop_yield # ha / kg
        else:
            luc_area = (crop_area_now - crop_area_past) / crop_area_now * 1 / crop_yield # ha / kg

        return luc_area
    
    def get_irrigation_volume_and_methods(self, act) -> Tuple[float, float, dict]: 
        """
        The irrigation volume is estimated based on crop and country specific data.
        If irrigation volume data for the specific crop and location is not available, the irrigation volume from the closest available location is used, and a warning is printed.
        The shares of irrigation methods are estimated based on country specific data according to the world food lca database (wfldb) guidelines. If data for the specific location is not available, the shares from the closest available location are used.
        """

        name_lookup = dict(zip(self.name_matching["name activity"], self.name_matching["name water use"]))
        name = name_lookup[act.get("name")]
        location = act.get("location")

        irrigation_volume = pd.to_numeric(self.water_use.loc[self.water_use["ISO2"] == location, name].values[0], errors="coerce") #repalce non-numerical strings by na (here countries where no data for this crop is available)
        irrigation_method_shares = {}

        if pd.isna(irrigation_volume):
            irrigation_values_other_countries = list(self.water_use.loc[self.water_use[name] != "No production", "ISO2"])
            closest_location = self.find_closest_available_location(irrigation_values_other_countries, location)
            irrigation_volume = pd.to_numeric(self.water_use.loc[self.water_use["ISO2"] == closest_location, name].values[0], errors="coerce") / 1000 #m3 / kg
            print(f'Irrigation of {act.get("name")} in {location} is not numeric. Setting irrigation volume to {irrigation_volume} based on value from closest available location {closest_location}.')
        else:
            irrigation_volume = irrigation_volume / 1000  # m3 / kg

        if location in list(self.share_irrigation_methods["ISO2"]):
            irrigation_method_shares["sprinkler"] = self.share_irrigation_methods.loc[self.share_irrigation_methods["ISO2"] == location, "share sprinkler irrigation"].values[0]
            irrigation_method_shares["drip"] = self.share_irrigation_methods.loc[self.share_irrigation_methods["ISO2"] == location, "share drip irrigation"].values[0]
        else:
            closest_location = self.find_closest_available_location(list(self.share_irrigation_methods["ISO2"]), location)
            irrigation_method_shares["sprinkler"] = self.share_irrigation_methods.loc[self.share_irrigation_methods["ISO2"] == closest_location, "share sprinkler irrigation"].values[0]
            irrigation_method_shares["drip"] = self.share_irrigation_methods.loc[self.share_irrigation_methods["ISO2"] == closest_location, "share drip irrigation"].values[0]
        
        irrigation_method_shares["surface"] = 1 - irrigation_method_shares["sprinkler"] - irrigation_method_shares["drip"]
        efficiency_factor = irrigation_method_shares["sprinkler"] * 0.75 + irrigation_method_shares["drip"] * 0.9 + irrigation_method_shares["surface"] * 0.45 # irrigation efficiencies from FAO 1989 (https://www.fao.org/4/T7202E/t7202e08.htm)
        
        final_irrigation_volume = irrigation_volume / efficiency_factor

        return final_irrigation_volume, efficiency_factor, irrigation_method_shares
    
    def find_closest_available_location(self, available_locations, location) -> str:
        """
        Identify the geographically closest location with an activity having the targeted name and return it.
        If no activity is found, return None.
        """

        distances = []

        for available_location in available_locations:
            distance_row = self.countries_weighted_distances[
                (self.countries_weighted_distances["iso_d2"] == location) &
                (self.countries_weighted_distances["iso_o2"] == available_location)
            ]
            if not distance_row.empty:
                val = distance_row["distwces"].iloc[0]
                dist = val if not pd.isna(val) else distance_row["dist"].iloc[0] #use population-density weighted distance if available; else fallback to simple distance between largest cities
                if type(dist) == str:
                    raise RuntimeError(f'Distance value {dist} between {location} and {available_location} is not numeric.')
                distances.append((available_location, dist))

        if not distances:
            return None
        
        return min(distances, key=lambda x: x[1])[0]

    def get_land_use_change_market_activity(self, eidb, afdb, msdb, bio, act, crop_type) -> dict:
        """
        Identify the market for land use change activity for the specific crop type and location.
        If it does not exist, it is created by modifying the closest available market for land use change activity.
        """

        location = act.get("location")

        luc_market_act_list = list(ws.get_many(eidb,
                ws.either(
                    ws.equals("name",f'market for land use change, {crop_type}'),
                    ws.equals("name",f'market group for land use change, {crop_type}')),
                ws.equals("location",location)
            ))

        if bool(luc_market_act_list):
            return luc_market_act_list[0]
        else:
            luc_market_act = self.activity_generator.get_activity(eidb, afdb, msdb, bio, f'market for land use change, {crop_type}', location) #if not already existing, this gets the closest available market for land use change activity.
            
            if "This and all upstream activites were modified" not in luc_market_act.get("comment"):
                name = act.get("name")
                LU_carbon_stock = {}
                net_primary_production = self.get_NPP(location)
                LUC_shares = self.get_shares_of_land_transformation(location)
                carbon_stock_new_LU = self.get_carbon_stock(location, crop_type, name)
                for land_use_type in LUC_shares:
                    if LUC_shares[land_use_type] > 0:
                        LU_carbon_stock[land_use_type] = self.get_carbon_stock(location, land_use_type, None)
                    else:
                        LU_carbon_stock[land_use_type] = 0
                
                land_transforming_acts = self.create_or_modify_transforming_activities(eidb, msdb, location, LU_carbon_stock, carbon_stock_new_LU, net_primary_production, crop_type)
                land_tenure_act = self.modify_land_tenure_activity(crop_type, eidb, afdb, msdb, bio, location, LUC_shares, land_transforming_acts)
                self.modify_land_use_change_activity(eidb, afdb, bio, msdb, crop_type, location, net_primary_production, land_tenure_act, name, LUC_shares)
                #luc_market_act = self.create_land_use_change_market_activity(crop_type, msdb, location, luc_act)
                luc_market_act["comment"] = luc_market_act["comment"] + f'This and all upstream activites were modified to include the correct numerical values for land use change in {location}.'

            return luc_market_act
    
    def get_NPP(self,location) -> float:
        """
        Get net primary production values for the most appropriate global region for the location of the activity.
        If no NPP value is found for any of the containing regions, a global average NPP value is used.
        """

        containing_regions = self.get_larger_regions(location)
        match = next((s for s in containing_regions if s in list(self.npp_values.iloc[0:-1]["Short"])), "GLO")
        NPP_value = self.npp_values.loc[self.npp_values["Short"] == match, "NPP_0"].values[0] / 1000 # converting from kg C / ha / yr to ton C / ha / yr

        return NPP_value
    
    def get_larger_regions(self, location) -> list:
        """
        Identify the larger geographical regions containing the location of the activity using the geomatcher library and return them in a list.
        """

        geo = geomatcher.Geomatcher()
        containing_regions = geo.within(location,biggest_first=False)
        containing_regions_no_tuples = []

        for loc in containing_regions:
            if isinstance(loc, tuple):
                containing_regions_no_tuples.append(loc[1])
            else:
                containing_regions_no_tuples.append(loc)

        return containing_regions_no_tuples
    
    def get_shares_of_land_transformation(self, location) -> dict:
        """
        Get the shares for different land use types contributing to land use change based on the crop area expansion and contraction data for the location of the activity.
        """

        LUC_shares = {}
        crop_area_expansion, crop_area_contraction, crop_area_contraction_annual, crop_area_contraction_perennial = self.get_crop_area_expansion_and_contration(location)

        share_forest_and_grassland = 1 - crop_area_contraction / crop_area_expansion

        if share_forest_and_grassland < 0:
            LUC_shares["primary forest"] = 0
            LUC_shares["secondary forest"] = 0
            LUC_shares["grassland"] = 0
            LUC_shares["annual crop"] = crop_area_contraction_annual / crop_area_contraction
            LUC_shares["perennial crop"] = crop_area_contraction_perennial / crop_area_contraction
        else:
            forest_area_change, grassland_area_change = self.get_forest_and_grassland_area_contraction(location)
            if forest_area_change <= 0 and grassland_area_change <= 0:
                print("No forest or grassland area available for land use change. Assuming land use change coming from annual and perennial crops.")
                LUC_shares["primary forest"] = 0
                LUC_shares["secondary forest"] = 0
                LUC_shares["grassland"] = 0
                LUC_shares["annual crop"] = crop_area_contraction_annual / crop_area_contraction
                LUC_shares["perennial crop"] = crop_area_contraction_perennial / crop_area_contraction
            else:
                if forest_area_change <= 0:
                    grassland = share_forest_and_grassland
                    forest_total = 0
                elif grassland_area_change <= 0:
                    forest_total = share_forest_and_grassland
                    grassland = 0
                else:
                    forest_total = share_forest_and_grassland * forest_area_change / (forest_area_change + grassland_area_change)
                    grassland = share_forest_and_grassland * grassland_area_change / (forest_area_change + grassland_area_change)

                LUC_shares["primary forest"], LUC_shares["secondary forest"] = self.get_primary_and_secondary_forest_shares(location, forest_total)
                LUC_shares["grassland"] = max(0, min(grassland, 1)) #trim to 0 - 1 because it is about the shares
                LUC_shares["annual crop"] = (1 - share_forest_and_grassland) * crop_area_contraction_annual / crop_area_contraction
                LUC_shares["perennial crop"] = (1 - share_forest_and_grassland) * crop_area_contraction_perennial / crop_area_contraction

        return LUC_shares
    
    def get_crop_area_expansion_and_contration(self, location) -> Tuple[float, float, float, float]:
        """
        Calculate crop area expansion and contraction over the past 20 years for the location of the activity based on the crop cultivation area data.
        """

        crop_area_expansion = 0
        crop_area_contraction = 0
        crop_area_contraction_annual = 0
        crop_area_contraction_perennial = 0

        crop_type_lookup = dict(zip(self.crop_type_faostat["name faostat"], self.crop_type_faostat["crop type"]))

        for crop in self.crop_area_now.loc[(self.crop_area_now["ISO2"] == location),"Item"].unique():
            crop_type = crop_type_lookup[crop]

            crop_area_now = self.crop_area_now.loc[(self.crop_area_now["ISO2"] == location) & (self.crop_area_now["Item"] == crop),"Value"].mean()
            crop_area_past = self.crop_area_past.loc[(self.crop_area_past["ISO2"] == location) & (self.crop_area_past["Item"] == crop),"Value"].mean()
            crop_area_now = np.nan_to_num(crop_area_now)
            crop_area_past = np.nan_to_num(crop_area_past)

            if crop_area_now > crop_area_past:
                crop_area_expansion += crop_area_now - crop_area_past
            else:
                crop_area_contraction += crop_area_past - crop_area_now
                if crop_type == "annual crop":
                    crop_area_contraction_annual += crop_area_past - crop_area_now
                else:
                    crop_area_contraction_perennial += crop_area_past - crop_area_now
        
        return crop_area_expansion, crop_area_contraction, crop_area_contraction_annual, crop_area_contraction_perennial
    
    def get_forest_and_grassland_area_contraction(self, location) -> Tuple[float, float]:
        """
        Calculate forest and grassland area contraction over the past 20 years for the location of the activity based on the land use area data.
        """

        forrest_area_now = self.land_use_now.loc[(self.land_use_now["ISO2"] == location) & (self.land_use_now["Item"] == "Forest land"),"Value"].mean()
        forrest_area_past = self.land_use_past.loc[(self.land_use_past["ISO2"] == location) & (self.land_use_past["Item"] == "Forest land"),"Value"].mean()
        grassland_area_now = self.land_use_now.loc[(self.land_use_now["ISO2"] == location) & (self.land_use_now["Item"] == "Permanent meadows and pastures"),"Value"].mean()
        grassland_area_past = self.land_use_past.loc[(self.land_use_past["ISO2"] == location) & (self.land_use_past["Item"] == "Permanent meadows and pastures"),"Value"].mean()
        for value in [forrest_area_now, forrest_area_past, grassland_area_now, grassland_area_past]:
            if np.isnan(value):
                print(f'Value for forest or grasland area in {location} is not available. Setting to 0.')
                value = 0
        forest_area_change = forrest_area_past - forrest_area_now
        grassland_area_change = grassland_area_past - grassland_area_now

        return forest_area_change, grassland_area_change
    
    def get_primary_and_secondary_forest_shares(self, location, forest_total) -> Tuple[float, float]:
        """
        Calculate the shares of primary and secondary forest contributing to forest area contraction based on the areas of primary and total forest for the location of the activity.
        """

        forest_area = self.land_use_now.loc[(self.land_use_now["ISO2"] == location) & (self.land_use_now["Item"] == "Forest land"),"Value"].mean()
        primary_forest_area = self.land_use_now.loc[(self.land_use_now["ISO2"] == location) & (self.land_use_now["Item"] == "Primary Forest"),"Value"].mean()
        if np.isnan(primary_forest_area):
            primary_forest_area = 0

        forest_primary = forest_total * primary_forest_area / forest_area
        forest_secondary = forest_total * (1 - primary_forest_area / forest_area)

        return forest_primary, forest_secondary
    
    def get_carbon_stock(self, location, land_use_type, name) -> float:
        """
        Get carbon stock values for the different land use types based on the location of the activity and, if relevant, the type of crop.
        """

        climate_zone_shares = list(self.climate_zones_by_country[self.climate_zones_by_country["ISO2"] == location].iloc[0])[1:]
        if name and "sugar cane" in name.lower():
            carbon_stock_sugar_cane = list(self.carbon_stock_sugar_cane.iloc[0])
            carbon_stock = sum([x * y for x, y in zip(carbon_stock_sugar_cane, climate_zone_shares)])
        elif name and "coconuts" in name.lower():
            carbon_stock = 75
        elif name and "oil palm fruit" in name.lower():
            carbon_stock = 60
        elif land_use_type == "annual crop":
            carbon_stock = 0
        elif land_use_type == "perennial crop":
            carbon_stock_perennial = list(self.carbon_stock_perennial.iloc[0])[0:-2]
            carbon_stock = sum([x * y for x, y in zip(carbon_stock_perennial, climate_zone_shares)])
        elif land_use_type == "grassland":
            carbon_stock_grassland = list(self.carbon_stock_grassland.iloc[0])
            carbon_stock = sum([x * y for x, y in zip(carbon_stock_grassland, climate_zone_shares)])
        elif land_use_type == "primary forest" or land_use_type == "secondary forest":
            containing_regions = self.get_larger_regions(location)
            match = next((s for s in containing_regions if s in list(self.carbon_stock_dom.iloc[0:-1]["Short"])), "GLO")
            carbon_stock_dom = self.carbon_stock_dom.loc[self.carbon_stock_dom["Short"] == match, "DOM"].values[0]
            carbon_stock_biomass = self.carbon_stock_forest.loc[self.carbon_stock_forest["ISO2"] == location, "carbon stock"].iloc[0]
            if np.isnan(carbon_stock_biomass):
                carbon_stock_biomass = 0
                print(f'No carbon stock for forest available in: {location}. Setting to 0.')

            carbon_stock_forests = carbon_stock_biomass + carbon_stock_dom
            bm_factor_primary_forest, bm_factor_secondary_forest = self.get_forest_bm_factors(location)

            if land_use_type == "primary forest":
                carbon_stock = carbon_stock_forests * bm_factor_primary_forest
            else:
                carbon_stock = carbon_stock_forests * bm_factor_secondary_forest
        else:
            raise ValueError("Land use type not recognized.")

        return carbon_stock
    
    def get_forest_bm_factors(self, location) -> Tuple[float, float]:
        """
        Carbon in biomass is only provided for overall forests.
        This function estimates the carbon stored in biomass for primary and secondary forests based on the share of primary and secondary forest area within the total forest area of a country
        and the assumption that the biomass density of secondary forest is 74% of primary forest as done in ecoinvent v.3.11.
        """

        forest_area = self.land_use_now.loc[(self.land_use_now["ISO2"] == location) & (self.land_use_now["Item"] == "Forest land"),"Value"].mean()
        primary_forest_area = self.land_use_now.loc[(self.land_use_now["ISO2"] == location) & (self.land_use_now["Item"] == "Primary Forest"),"Value"].mean()
        if np.isnan(primary_forest_area):
            bm_factor_primary_forest = 0
            bm_factor_secondary_forest = 1
        else:
            share_primary_forest_area = primary_forest_area / forest_area
            bm_factor_primary_forest = 1 / (share_primary_forest_area + 0.74 * (1 - share_primary_forest_area)) #assuming that the biomass density of secondary forest is 74% of primary forest
            bm_factor_secondary_forest = 0.74 * bm_factor_primary_forest

        return bm_factor_primary_forest, bm_factor_secondary_forest
    
    def create_or_modify_transforming_activities(self, eidb, msdb, location, LU_carbon_stock, carbon_stock_new_LU, net_primary_production, crop_type) -> dict:
        """
        Finds existing land transformation activities for the specific location and crop type.
        If they exist, they are returned. If not, they are created by modifying the values of the closest available land transformation activities for the same crop type.
        """

        land_transforming_acts = {}
        
        if crop_type == "annual crop":
            VEG_div_NPP = {              #Ratio between biomass and NPP in Australia, which is the location of the selected reference activities in ecoinvent v3.11 because it has all land use change types (DOM seems to be neglected in ecoinvent for some reason)
                "primary forest": 45.43,   #Ratio of secondary to primary forest only 0.67 for Australia for whatever reason
                "secondary forest": 30.87,
                "perennial crop": 2.86
            }
            reference_location = "AU" #Australia
        else:
            VEG_div_NPP = {              #Ratio between biomass and NPP in Indonesia, which is the location of the selected reference activities in ecoinvent v3.11 because it has all land use change types (DOM seems to be neglected in ecoinvent for some reason)
                "primary forest": 12.74,
                "secondary forest": 8.62
            }
            reference_location = "ID" #Indonesia

        for land_use_type in LU_carbon_stock:
            new_transforming_act_list = list(ws.get_many(eidb, 
                ws.either(
                        ws.equals("name", f'clear-cutting, {land_use_type} to arable land, {crop_type}'),
                        ws.equals("name", f'land already in use, {land_use_type}land to {crop_type}')
                    ),
                ws.equals("location", location)
            ))
            if bool(new_transforming_act_list):
                land_transforming_acts[land_use_type] = new_transforming_act_list[0]   #if existing land transforming activity for this country and crop type exists in the eidb --> return it.
            else:
                msdb[:] = [
                    act for act in msdb
                    if not (
                        act.get("location") == location and
                        act.get("name") in {
                            f'clear-cutting, {land_use_type} to arable land, {crop_type}',
                            f'land already in use, {land_use_type}land to {crop_type}'
                        }
                    )
                ]
                
                transforming_act_reference = list(ws.get_many(eidb, #get transforming activity from AU (annual crops) or ID (perennial crops) as reference activities to create and modify the activity at the new location
                    ws.either(
                            ws.equals("name", f'clear-cutting, {land_use_type} to arable land, {crop_type}'),
                            ws.equals("name", f'land already in use, {land_use_type}land to {crop_type}')
                        ),
                    ws.equals("location", reference_location)
                ))[0]

                new_transforming_act = copy.deepcopy(transforming_act_reference)
                new_transforming_act["location"] = location
                new_transforming_act["database"] = "meat_substitutes_new"
                new_transforming_act["comment"] = f'Created based on activity for {reference_location} with the same name by adapting values to {location}.'
                new_transforming_act["code"] = activity_hash(new_transforming_act)
                msdb.append(new_transforming_act)

                for exc in ws.production(new_transforming_act):
                    exc["location"] = location
                if land_use_type == "primary forest" or land_use_type == "secondary forest" or land_use_type == "perennial crop":
                    for exc in ws.technosphere(new_transforming_act):
                        technosphere_act = list(ws.get_many(eidb,
                            ws.equals("name", exc.get("name")),
                            ws.equals("location", exc.get("location"))
                        ))[0]
                        exc["input"] = (technosphere_act.get("database"), technosphere_act.get("code"))
                        factor = 1 / VEG_div_NPP[land_use_type] * LU_carbon_stock[land_use_type] / net_primary_production #changing the ratio of vegetation biomass to net primary production from AU to new location to adapt values for biomass burning
                        scale_exchange(exc, factor)
                for exc in ws.biosphere(new_transforming_act):
                    if exc["name"] == "Occupation, construction site":
                        set_exchange_amount(exc, 10000 / (net_primary_production * 1000) / 52) # 10000 m2 / ha / (net primary production in ton C / ha / yr * 1000 kg / ton) / 52 weeks per year to get the occupation in m2 * week
                    elif "Transformation" in exc["name"]:
                        set_exchange_amount(exc, 10000 / (net_primary_production * 1000)) # 10000 m2 / ha / (net primary production in ton C / ha / yr * 1000 kg / ton)
                    elif exc["name"] == "Carbon, organic, decrease in soil or biomass stock":
                        set_exchange_amount(exc, (LU_carbon_stock[land_use_type] - carbon_stock_new_LU) / net_primary_production) # change in carbon stock / net primary production in ton C / ha / yr to get the amount in kg C per reference unit
                    elif exc["name"] == "Carbon, organic, increase in soil or biomass stock":
                        set_exchange_amount(exc, -(LU_carbon_stock[land_use_type] - carbon_stock_new_LU) / net_primary_production) # change in carbon stock / net primary production in ton C / ha / yr to get the amount in kg C per reference unit; - sign because it is an increase in carbon stock
                    elif exc["name"] == "Carbon dioxide, from soil or biomass stock":
                        if land_use_type == "primary forest" or land_use_type == "secondary forest":
                            carbon_share_burned = 0.035 #share of carbon that is burned from biomass (wihtout DOM in ecoinvent v3.11)
                        else:
                            carbon_share_burned = 0
                        set_exchange_amount(exc,(LU_carbon_stock[land_use_type] - carbon_stock_new_LU) * 44/12 / net_primary_production * (1-carbon_share_burned)) # change in carbon stock * molar mass CO2 / molar mass C / net primary production in ton C / ha / yr to get the amount in kg CO2 per reference unit; 1-carbon_share_burned accounts for the share of carbon that is emitted in other forms than CO2 from biomass burning
                    elif exc["name"] == "Carbon dioxide, to soil or biomass stock":
                        set_exchange_amount(exc,-(LU_carbon_stock[land_use_type] - carbon_stock_new_LU) * 44/12 / net_primary_production) # change in carbon stock * molar mass CO2 / molar mass C / net primary production in ton C / ha / yr to get the amount in kg CO2 per reference unit; 1-carbon_share_burned accounts for the share of carbon that is emitted in other forms than CO2 from biomass burning; - sign because it is a decrease in carbon emissions
                    elif "Energy, gross calorific value" in exc["name"]:
                        set_exchange_amount(exc,(LU_carbon_stock[land_use_type] - carbon_stock_new_LU) / net_primary_production * 40) # 40 MJ / kg C to get energy released from biomass
                    else:
                        factor = 1 / VEG_div_NPP[land_use_type] * LU_carbon_stock[land_use_type] / net_primary_production #changing the ratio of vegetation biomass to net primary production from AU to new location to adapt values for biomass burning
                        scale_exchange(exc, factor)

                land_transforming_acts[land_use_type] = new_transforming_act

        return land_transforming_acts

    def modify_land_tenure_activity(self, crop_type, eidb, afdb, msdb, bio, location, LUC_shares, land_transforming_acts) -> dict:
        """
        Identifies the market for land tenure activity for the specific crop type and location.
        If it exists, it is returned.
        If not, it is created by modifying the closest available market for land tenure activity for the same crop type and adapting the exchanges to reflect the shares of land use change in the new location.
        """

        land_tenure_act_list = list(ws.get_many(eidb,
                ws.either(
                    ws.equals("name",f'market for land tenure, arable land, measured as carbon net primary productivity, {crop_type}'),
                    ws.equals("name",f'market group for land tenure, arable land, measured as carbon net primary productivity, {crop_type}')),
                ws.equals("location",location)
            ))

        if bool(land_tenure_act_list):
            return land_tenure_act_list[0]   #if existing land tenure activity for this country and crop type exists in the eidb --> return it.
        else:                           #if not, take the one from msdb (which is created based on the closest one in the eidb but with the values of the closest location) and modify the exchanges to reflect the shares of land use change in the new location
            land_tenure_act = self.activity_generator.get_activity(eidb, afdb, msdb, bio, f'market for land tenure, arable land, measured as carbon net primary productivity, {crop_type}', location) #if not already existing, this gets the closest available land tenure market activity.
        
        exchanges = land_tenure_act.get("exchanges", [])
        exchanges[:] = [exc for exc in exchanges if exc.get("type") == "production"] #remove all exising exchanges (except for the production exchange) that still contain the values from the closest location

        for land_use_type in LUC_shares: #create the new land tenure exchanges based on the shares for this location
            if LUC_shares[land_use_type] > 0:
                transforming_act = land_transforming_acts[land_use_type]

                exchange = {
                    "amount": LUC_shares[land_use_type],
                    "uncertainty type": 0,
                    "loc": LUC_shares[land_use_type],
                    "type": "technosphere",
                    "production volume": None,
                    "product": transforming_act.get("reference product"),
                    "name": transforming_act.get("name"),
                    "unit": transforming_act.get("unit"),
                    "location": location,
                    "database": transforming_act.get("database"),
                    "input": (transforming_act.get("database"), transforming_act.get("code")),
                    "output": (land_tenure_act.get("database"), land_tenure_act.get("code"))
                }

                land_tenure_act["exchanges"].append(exchange)
        
        return land_tenure_act

    def modify_land_use_change_activity(self, eidb, afdb, bio, msdb, crop_type, location, net_primary_production, land_tenure_act, name, LUC_shares):
        """
        Identifies the land use change activity for the specific crop type and location.
        If it exists, it is returned.
        If not, it is created by modifying the closest available land use change activity for the same crop type
        and adapting the exchanges to reflect the appropriate land tenure exchange and emissions from soil organic carbon changes and peat soils.
        """
        
        land_use_change_act_list = list(ws.get_many(eidb,
                ws.equals("name",f'land use change, {crop_type}'),
                ws.equals("location",location)
            ))

        if bool(land_use_change_act_list):
            return   #if existing land use change activity for this country and crop type exists in the eidb --> do not change anything.
        else:                           #if not, take the one from msdb (which is created based on the closest one in the eidb but with the values of the closest location) and modify the exchanges to reflect the shares of land use change in the new location
            land_use_change_act = self.activity_generator.get_activity(eidb, afdb, msdb, bio, f'land use change, {crop_type}', location) #if not already existing, this gets the closest available land use change activity.
        
        for exc in list(land_use_change_act.get("exchanges")): #removing existing biosphere and technosphere flows related to emissions from soil organic carbon and peat soils that are still based on the values from the closest location
            if exc.get("type") == "biosphere" or exc.get("type") == "technosphere":
                land_use_change_act.get("exchanges").remove(exc)

        #pedigree: reliability = 2, completeness = 2, temporal accuracy = 5, geographical accuracy = 2, technological accuracy = 1 based on ecoinvent --> scale = 0.048725
        land_tenure_exchange = {
            "amount": net_primary_production * 1000 / 20, # from tons/ha/yr to kg/ha/(1/20yr) to distribute impacts across the first 20 years after land use change occurs
            "uncertainty type": 2,
            "loc": np.log(net_primary_production * 1000 / 20),
            "scale": 0.048725,
            "shape": np.nan,
            "minimum": np.nan,
            "maximum": np.nan,
            "type": "technosphere",
            "production volume": None,
            "product": land_tenure_act.get("reference product"),
            "name": land_tenure_act.get("name"),
            "unit": land_tenure_act.get("unit"),
            "location": location,
            "database": land_tenure_act.get("database"),
            "input": (land_tenure_act.get("database"), land_tenure_act.get("code")),
            "output": (land_use_change_act.get("database"), land_use_change_act.get("code"))
        }
        land_use_change_act["exchanges"].append(land_tenure_exchange)

        #calculating emissions from soil organic carbon changes and peat soils after land use change
        SOC_CO2_emissions, SOC_N2O_emissions = self.get_SOC_stock_change_emissions(location, crop_type, name, LUC_shares)
        peat_CO2, peat_CH4, peat_N2O = self.get_peat_emissions(location, crop_type, name, LUC_shares)

        self.add_soc_and_peat_exchanges(bio, land_use_change_act, SOC_CO2_emissions, SOC_N2O_emissions, peat_CO2, peat_CH4, peat_N2O) #adding the calculated emissions as biosphere exchanges to the land use change activity
    
    def create_land_use_change_market_activity(self, crop_type, msdb, location, luc_act) -> dict:
        """
        Create a market for land use change activity for the specific crop type and location.
        """

        land_use_change_market_activity = {
            "classifications": [],
            "comment": f'New land use change market activity created for {location} based on the methods used in ecoinvent v.3.11.',
            "location": location,
            "database": "meat_substitutes_new",
            "code": None,
            "categories": None,
            "name": f'market for land use change, {crop_type}',
            "reference product": f'land use change, {crop_type}',
            "unit": "hectare",
            "exchanges": []
        }

        msdb.append(land_use_change_market_activity)
        land_use_change_market_activity["code"] = activity_hash(land_use_change_market_activity)

        production_exchange = {
            "amount": 1,
            "uncertainty type": 0,
            "loc": 1,
            "type": "production",
            "production volume": None,
            "product": f'land use change, {crop_type}',
            "name": f'market for land use change, {crop_type}',
            "unit": "hectare",
            "location": location,
            "database": "meat_substitutes_new"
        }
        land_use_change_market_activity["exchanges"].append(production_exchange)
        
        land_use_change_exchange = {
            "amount": 1,
            "uncertainty type": 0,
            "loc": 1,
            "type": "technosphere",
            "production volume": None,
            "product": luc_act.get("reference product"),
            "name": luc_act.get("name"),
            "unit": luc_act.get("unit"),
            "location": location,
            "database": luc_act.get("database"),
            "input": (luc_act.get("database"), luc_act.get("code")),
            "output": (land_use_change_market_activity.get("database"), land_use_change_market_activity.get("code"))
        }

        land_use_change_market_activity["exchanges"].append(land_use_change_exchange)
        return land_use_change_market_activity
    
    def get_SOC_stock_change_emissions(self, location, crop_type, name, LUC_shares) -> Tuple[float, float]:
        """
        Calculate soil organic carbon stock changes and related emissions of CO2 and N20 by comparing carbon stock values for the different land use types before and after land use change.
        """

        #for all calculations full tillage and medium inputs were assumed for cropland --> these stock_change_factors are equal to 1
        soc_stock_change = 0
        
        soc_stock_baseline = float(self.SOC_stock_by_country.loc[self.SOC_stock_by_country["ISO2"] == location, "Organic C Stock Mineral Soils (Tonnes C / ha)"].values[0])
        climate_zone_shares = list(self.climate_zones_by_country[self.climate_zones_by_country["ISO2"] == location].iloc[0])[1:]

        if "rice" in name.lower():
            stock_change_factor = self.cropland_SOC_stock_change_factors.loc[self.cropland_SOC_stock_change_factors["crop type"] == crop_type, "rice"].values[0]
        else:
            stock_change_factors = list(self.cropland_SOC_stock_change_factors.loc[(self.cropland_SOC_stock_change_factors["crop type"] == "annual crop")].values[0])[1:-1]
            stock_change_factor = sum([x * y for x, y in zip(stock_change_factors, climate_zone_shares)])
        soc_stock_new = soc_stock_baseline * stock_change_factor

        for land_use_type in LUC_shares:
            if land_use_type == "primary forest" or land_use_type == "secondary forest" or land_use_type == "grassland":
                soc_stock_change += (soc_stock_baseline - soc_stock_new) * LUC_shares[land_use_type] #stock change fator is one for forest and grassland
            else:
                stock_change_factors_old = list(self.cropland_SOC_stock_change_factors.loc[(self.cropland_SOC_stock_change_factors["crop type"] == land_use_type)].values[0])[1:-1]
                stock_change_factor_old = sum([x * y for x, y in zip(stock_change_factors_old, climate_zone_shares)])
                soc_stock_change += (soc_stock_baseline * stock_change_factor_old - soc_stock_new) * LUC_shares[land_use_type]

        SOC_related_CO2 = soc_stock_change * 44/12 * 1000 / 20 # from ton C / ha to kg CO2 / ha / (1/20yr) to distribute impacts across the first 20 years after land use change occurs
        SOC_related_N20 = soc_stock_change * 1/11 * 0.01 * 44/14 * 1000 / 20 #1/11 is the N:C ratio in soils and 0.01 the share of N being emitted as N20. The rest converts t N20/ha to kg N20/ha/(1/20yr)

        return SOC_related_CO2, SOC_related_N20
    
    def get_peat_emissions(self, location, crop_type, name, LUC_shares) -> Tuple[float, float, float]:
        """
        Calculate emissions of CO2, CH4 and N2O from peat soils by comparing emission factors for the different land use types before and after land use change
        and assuming that the share of peat land area within the total land area of a country is affected equally by all land use changes.
        """

        peat_CO2 = 0
        peat_CH4 = 0
        peat_N2O = 0

        share_peat_land_area = self.peat_land_area.loc[self.peat_land_area["ISO2"] == location, "share peat land"].values[0]
        climate_zone_shares = self.climate_zones_by_country[self.climate_zones_by_country["ISO2"] == location].drop(columns=["ISO2"]).values[0].astype(float)

        if "rice" in name.lower():
            crop_type = "rice"
        
        peat_emission_factors_CO2 = self.peat_emissions_CO2.loc[self.peat_emissions_CO2["land use type"] == crop_type].drop(columns=["land use type"]).values[0].astype(float)
        peat_emission_factors_CH4 = self.peat_emissions_CH4.loc[self.peat_emissions_CH4["land use type"] == crop_type].drop(columns=["land use type"]).values[0].astype(float)
        peat_emission_factors_N2O = self.peat_emissions_N2O.loc[self.peat_emissions_N2O["land use type"] == crop_type].drop(columns=["land use type"]).values[0].astype(float)

        peat_CO2_new = np.sum(peat_emission_factors_CO2 * climate_zone_shares) * share_peat_land_area
        peat_CH4_new = np.sum(peat_emission_factors_CH4 * climate_zone_shares) * share_peat_land_area
        peat_N2O_new = np.sum(peat_emission_factors_N2O * climate_zone_shares) * share_peat_land_area

        for land_use_type in LUC_shares:
            peat_emission_factors_CO2 = self.peat_emissions_CO2.loc[self.peat_emissions_CO2["land use type"] == land_use_type].drop(columns=["land use type"]).values[0].astype(float)
            peat_emission_factors_CH4 = self.peat_emissions_CH4.loc[self.peat_emissions_CH4["land use type"] == land_use_type].drop(columns=["land use type"]).values[0].astype(float)
            peat_emission_factors_N2O = self.peat_emissions_N2O.loc[self.peat_emissions_N2O["land use type"] == land_use_type].drop(columns=["land use type"]).values[0].astype(float)

            peat_CO2_previous = np.sum(peat_emission_factors_CO2 * climate_zone_shares) * share_peat_land_area
            peat_CH4_previous = np.sum(peat_emission_factors_CH4 * climate_zone_shares) * share_peat_land_area
            peat_N2O_previous = np.sum(peat_emission_factors_N2O * climate_zone_shares) * share_peat_land_area

            peat_CO2 += (peat_CO2_new - peat_CO2_previous) * LUC_shares[land_use_type] * 44 / 12 * 1000 #to get from ton CO2-C / ha / year to kg CO2 / ha / year
            peat_CH4 += (peat_CH4_new - peat_CH4_previous) * LUC_shares[land_use_type]  * 1000 #to get from ton CH4 / ha / year to kg CH4 / ha / year
            peat_N2O += (peat_N2O_new - peat_N2O_previous) * LUC_shares[land_use_type] * 44 / 14 * 1000 #to get from ton N2O-N / ha / year to kg N2O / ha / year

        return peat_CO2, peat_CH4, peat_N2O
    
    def add_soc_and_peat_exchanges(self, bio, land_use_change_activity, SOC_CO2_emissions, SOC_N2O_emissions, peat_CO2, peat_CH4, peat_N2O):
        """
        Add soil organic carbon and peat related emissions as biosphere exchanges to the land use change activity.
        """


        activities = []
        amounts = []
        if SOC_CO2_emissions + peat_CO2 > 0:
            activities.append(list(ws.get_many(bio, 
                ws.equals("name",'Carbon dioxide, from soil or biomass stock'),
                ws.equals("categories", ('air', 'non-urban air or from high stacks'))
            ))[0])
            amounts.append(SOC_CO2_emissions + peat_CO2)
            activities.append(list(ws.get_many(bio, 
                ws.equals("name",'Carbon, organic, decrease in soil or biomass stock'),
                ws.equals("categories", ('natural resource', 'in ground'))
            ))[0])
            amounts.append((SOC_CO2_emissions + peat_CO2) * 12/44)
        else:
            activities.append(list(ws.get_many(bio, 
                ws.equals("name",'Carbon dioxide, to soil or biomass stock'),
                ws.equals("categories", ('soil', 'agricultural'))
            ))[0])
            amounts.append(-(SOC_CO2_emissions + peat_CO2))
            activities.append(list(ws.get_many(bio, 
                ws.equals("name",'Carbon, organic, increase in soil or biomass stock'),
                ws.equals("categories", ('natural resource', 'in ground'))
            ))[0])
            amounts.append(-(SOC_CO2_emissions + peat_CO2) * 12/44)
            activities.append(list(ws.get_many(bio, 
                ws.equals("name",'Carbon dioxide, in air'),
                ws.equals("categories", ('natural resource', 'in air'))
            ))[0])
            amounts.append(-(SOC_CO2_emissions + peat_CO2))
        if SOC_N2O_emissions + peat_N2O > 0:
            activities.append(list(ws.get_many(bio, 
                ws.equals("name",'Dinitrogen monoxide'),
                ws.equals("categories", ('air', 'non-urban air or from high stacks'))
            ))[0])
            amounts.append(SOC_N2O_emissions + peat_N2O)
        if peat_CH4 > 0:
            activities.append(list(ws.get_many(bio, 
                ws.equals("name",'Methane, non-fossil'),
                ws.equals("categories", ('air', 'non-urban air or from high stacks'))
            ))[0])
            amounts.append(peat_CH4)
        if peat_CO2 / 44 * 12 + peat_CH4 / 18 * 12 > 0:
            activities.append(list(ws.get_many(bio, 
                ws.equals("name",'Energy, gross calorific value, in biomass'),
                ws.equals("categories", ('natural resource', 'biotic'))
            ))[0])
            amounts.append((peat_CO2 / 44 * 12 + peat_CH4 / 18 * 12) * 34.9) #34.9 MJ / kg C in peat

        for activity, amount in zip(activities, amounts):
            #pedigree: reliability = 2, completeness = 2, temporal accuracy = 5, geographical accuracy = 2, technological accuracy = 1 based on ecoinvent --> scale = 0.048725
            exchange = {
                "amount": amount,
                "uncertainty type": 2,
                "loc": np.log(amount),
                "scale": 0.048725,
                "shape": np.nan,
                "minimum": np.nan,
                "maximum": np.nan,
                "type": "biosphere",
                "production volume": None,
                "name": activity.get("name"),
                "unit": activity.get("unit"),
                "categories": activity.get("categories"),
                "database": activity.get("database"),
                "input": (activity.get("database"), activity.get("code")),
                "output": (land_use_change_activity.get("database"), land_use_change_activity.get("code"))
            }
    
            land_use_change_activity["exchanges"].append(exchange)

    def append_land_use_change_exchange(self, act, luc_market_act, luc_area):
        """
        Add a land use change exchange to an activity.
        """

        
        land_use_change_exchange = {
            "amount": luc_area,
            "uncertainty type": 0,
            "loc": luc_area,
            "type": "technosphere",
            "production volume": None,
            "product": luc_market_act.get("reference product"),
            "name": luc_market_act.get("name"),
            "unit": luc_market_act.get("unit"),
            "location": act.get("location"),
            "database": luc_market_act.get("database"),
            "input": (luc_market_act.get("database"), luc_market_act.get("code")),
            "output": (act.get("database"), act.get("code"))
        }

        act["exchanges"].append(land_use_change_exchange)

    def append_water_emission_flows(self, bio, act, irrigation_volume, irrigation_efficiency):
        """
        Add water emission flows to agricultural activities.
        They are calculated based on the different irrigation systems used in a specific country using the method of the world food LCA database (wfldb).
        """

        emission_amount_air = irrigation_volume * irrigation_efficiency #total blue water consumption of crop is emitted to air
        emission_to_ground_water = 0.2 * (irrigation_volume - emission_amount_air) #20% of the remaining water is assumed to be emitted to ground water based on the wfldb methodological guidelines
        emission_to_surface_water = 0.8 * (irrigation_volume - emission_amount_air) #80% of the remaining water is assumed to be emitted to surface water based on the wfldb methodological guidelines

        emission_categories = [("air", "non-urban air or from high stacks"), ("water", "ground-"), ("water", "surface water")]
        emission_amounts = [emission_amount_air,emission_to_ground_water,emission_to_surface_water]
        for i, emission_category in enumerate(emission_categories):
            water_emission_flow = list(ws.get_many(bio, 
                ws.equals("name",'Water'),
                ws.equals("categories", emission_category)
            ))[0]

            water_emission_exchange = {
                "amount": emission_amounts[i],
                "uncertainty type": 2,
                "loc": np.log(emission_amounts[i]),
                "scale": 0.011225, # based on pedigree: reliability = 3, completeness = 2, temporal correlation = 4, geographical correlation = 1, further technological correlation = 2 (same as irrigation activity)
                "shape": np.nan,
                "minimum": np.nan,
                "maximum": np.nan,
                "type": "biosphere",
                "production volume": None,
                "name": water_emission_flow.get("name"),
                "unit": water_emission_flow.get("unit"),
                "categories": water_emission_flow.get("categories"),
                "database": water_emission_flow.get("database"),
                "input": (water_emission_flow.get("database"), water_emission_flow.get("code")),
                "output": (act.get("database"), act.get("code"))
            }
    
            act["exchanges"].append(water_emission_exchange)

    def get_irrigation_market_activity(self, act, eidb, afdb, msdb, bio, irrigation_method_shares) -> dict:
        """
        Identify the market for irrigation activity for the specific country.
        If it exists, it is returned.
        If not, it is created by modifying the closest available market for irrigation activity for the same crop type
        and adapting the exchanges to reflect the irrigation water origin shares for this location.
        """

        location = act.get("location")
        name = "market for irrigation"
        
        irrigation_activity = list(ws.get_many(eidb,
                ws.equals("name","market for irrigation"),
                ws.equals("location",location)
            ))
        
        if bool(irrigation_activity):
            return irrigation_activity[0]
        else:
            irrigation_activity = self.activity_generator.get_activity(eidb, afdb, msdb, bio, name, location) #if not already existing, this gets the closest available market for irrigation.

            if "Irrigation values modified" not in irrigation_activity.get("comment"):
                if location not in list(self.irrigation_water_origin["ISO2"]):
                    share_groundwater = self.irrigation_water_origin.loc[self.irrigation_water_origin["ISO2"] == "GLO", "share groundwater"].values[0]
                else:
                    share_groundwater = self.irrigation_water_origin.loc[self.irrigation_water_origin["ISO2"] == location, "share groundwater"].values[0]
                share_surface_water = 1 - share_groundwater

                for exc in list(irrigation_activity.get("exchanges")):
                    if exc.get("type") == "technosphere":
                        irrigation_activity.get("exchanges").remove(exc)

                for irrigation_method in ["irrigation, drip", "irrigation, sprinkler", "irrigation, surface"]:
                    irrigation_method_act = self.activity_generator.get_activity(eidb, afdb, msdb, bio, irrigation_method, location)
                    for exc in ws.biosphere(irrigation_method_act):
                        if exc["name"] == "Water, river":
                            exc["amount"] = share_surface_water
                            exc["loc"] = 0
                            exc["scale"] = 0
                            exc["uncertainty type"] = 0
                        elif exc["name"] == "Water, well, in ground":
                            exc["amount"] = share_groundwater
                            exc["loc"] = 0
                            exc["scale"] = 0
                            exc["uncertainty type"] = 0
                        else:
                            raise ValueError(f'Unexpected exchange found in irrigation activity that is not related to water. {exc["name"]}')
                    self.append_irrigation_type_exchanges(irrigation_activity, irrigation_method_act, irrigation_method_shares[irrigation_method.split(", ")[1]])
                
                irrigation_activity["comment"] = irrigation_activity.get("comment", "") + " Irrigation values modified based on the irrigation volume calculated for the specific crop and location."
            
            return irrigation_activity
    
    def append_irrigation_market_activity(self, act, irrigation_activity, irrigation_volume):
        """
        Add a market for irrigation exchange to an activity.
        """

        location = act.get("location")

        irrigation_exchange = {
            "amount": irrigation_volume,
            "uncertainty type": 2,
            "loc": np.log(irrigation_volume),
            "scale": 0.011225, # based on pedigree: reliability = 3, completeness = 2, temporal correlation = 4, geographical correlation = 1, further technological correlation = 2
            "shape": np.nan,
            "minimum": np.nan,
            "maximum": np.nan,
            "type": "technosphere",
            "production volume": None,
            "product": irrigation_activity.get("reference product"),
            "name": irrigation_activity.get("name"),
            "unit": irrigation_activity.get("unit"),
            "location": location,
            "database": irrigation_activity.get("database"),
            "input": (irrigation_activity.get("database"), irrigation_activity.get("code")),
            "output": (act.get("database"), act.get("code"))
        }

        act["exchanges"].append(irrigation_exchange)

    def append_irrigation_type_exchanges(self, act, irrigation_type_activity, irrigation_volume):
        """
        Add irrigation type specific exchanges to the market for irrigation activity.
        """

        location = act.get("location")

        irrigation_type_exchange = {
            "amount": irrigation_volume,
            "uncertainty type": 0,
            "loc": irrigation_volume,
            "scale": np.nan,
            "shape": np.nan,
            "minimum": np.nan,
            "maximum": np.nan,
            "type": "technosphere",
            "production volume": None,
            "product": irrigation_type_activity.get("reference product"),
            "name": irrigation_type_activity.get("name"),
            "unit": irrigation_type_activity.get("unit"),
            "location": location,
            "database": irrigation_type_activity.get("database"),
            "input": (irrigation_type_activity.get("database"), irrigation_type_activity.get("code")),
            "output": (act.get("database"), act.get("code"))
        }

        act["exchanges"].append(irrigation_type_exchange)  
