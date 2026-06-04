import bw2data as bd
import bw2io as bi
import json
import re
import functools
from importlib import resources
from bw2data import Database, config
from bw2io.strategies.generic import set_code_by_activity_hash
from bw2data.backends.schema import ActivityDataset
import wurst
import wurst.searching as ws
from bw2io.strategies import (
    assign_only_product_as_production,
    change_electricity_unit_mj_to_kwh,
    convert_activity_parameters_to_list,
    drop_unspecified_subcategories,
    fix_localized_water_flows,
    fix_zero_allocation_products,
    link_iterable_by_fields,
    link_technosphere_based_on_name_unit_location,
    migrate_datasets,
    migrate_exchanges,
    normalize_biosphere_categories,
    normalize_biosphere_names,
    normalize_simapro_biosphere_categories,
    normalize_simapro_biosphere_names,
    normalize_units,
    set_code_by_activity_hash,
    sp_allocate_products,
    split_simapro_name_geo,
    strip_biosphere_exc_locations,
    update_ecoinvent_locations,
)
from bw2io.strategies.simapro import set_lognormal_loc_value_uncertainty_safe

location_pattern = r"\{(.*?)\}"
location_pattern_2 = ", U \{.*\}"



def add_af_location(db):
    """
    Add missing locations to agrifootprint datasets.
    """

    for act in db.data:
        
        act.update({"location": "unspecified"})
        if "{" in act["simapro metadata"]["Process name"]:
            match = re.findall(pattern=location_pattern, string=act["simapro metadata"]['Process name'])
            act["location"] = match[0]
            act["simapro metadata"]["Geography"] = match[0]
        
        for exc in act.get('exchanges'):
            if (
                "{" in exc.get("name")
                and ("technosphere" in exc.get("type")
                or "production" in exc.get("type"))
            ):
                match = re.findall(pattern=location_pattern, string=exc['name'])
                exc["location"] = match[0]
    return db

def change_ei_name(db):
    """
    Modify names of agrifootprint datasets and exchanges containing "ecoinvent" (exchanges linking to ecoinvent database) to match the names in ecoinvent.
    Also add location to those exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if (
                "ecoinvent" in exc.get('name')
                and 'production' not in exc.get('type')
            ):
                if 'Saw dust' in exc.get('name'):
                    act_name = 'market for sawdust, wet, measured as dry mass'
                    location = 'RoW'
                else:
                    x = exc['name'].split("| ")
                    match = re.findall(pattern=location_pattern, string=exc['name'])
                    location = match[0]
                    if (
                        x[1] == "market for "
                        or x[1] == "market group for "
                       ):
                        x1 = x[0].split(" {")
                        act_name = f"{x[1]}{x1[0].lower()}"
                    else:
                        act_name = x[1].rstrip()
                exc['name'] = act_name
                exc['location'] = location
    return db

def change_remaining_techno_acts(db):
    """
    Adjust exchange names, types, or categories for certain technosphere exchanges to match ecoinvent.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if exc.get('type') == 'technosphere':
                if (
                        'market for sodium hydroxide, without water, in 50% solution state' == exc.get('name')
                        and exc.get("location") == "GLO"
                ):
                    exc['location'] = "RoW"
                if (
                        'market for benzene' == exc.get('name')
                        and exc.get("location") == "GLO"
                ):
                    exc['location'] = "RoW"
                if (
                        'market for sodium bicarbonate' == exc.get('name')
                        and exc.get("location") == "GLO"
                ):
                    exc['location'] = "RoW"
                if (
                        'Hazardous waste, landfill' == exc.get('name')
                ):
                    exc["name"] = 'Hazardous waste disposed'
                    exc["type"] = "biosphere"
                    exc["categories"] = ('inventory indicator', 'waste')
                if (
                        'market for lime' == exc.get('name')
                ):
                    exc["name"] = 'market for limestone, milled, loose'
                if (
                        'market for scrap steel' == exc.get('name')
                ):
                    exc["name"] = 'market for waste steel'
                if exc["name"] in ["Overburden (deposited)",
                                   "Spoil, unspecified",
                                   "Tailings, unspecified",
                                   "Waste, nuclear, low and medium active/m3",
                                   "Slags",
                                   "Radioactive waste",
                                   "Waste, nuclear, high active/m3",
                                   "Waste in inert landfill",
                                   "Packaging waste, plastic",
                                   "Waste, toxic",
                                   "Zinc slag, unspecified",
                                   "Packaging waste, metal",
                                   "Chemical waste, inert",
                                   "Demolition waste, unspecified",
                                   "Waste, organic",
                                   "Mineral waste",
                                   "Zinc waste",
                                   "Municipal waste, unspecified",
                                   "Carcass meal",
                                   "Oil waste",
                                   "Jarosite",
                                   "Refractory",
                                   "Waste, industrial",
                                   "Bauxite residue, from aluminium production",
                                   "Radioactive tailings"]:
                    exc["type"] = "biosphere"

    return db

def unit_exchange_acts(db):
    """
    Adjust units and amounts for certain exchanges to match ecoinvent.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if (
                "heat production" in exc.get('name')
                and "kilowatt hour" == exc.get('unit')
            ):
                exc['unit'] = "megajoule"
                exc['amount'] *= 3.6
                exc['loc'] *= 3.6
            elif (
                "electricity, low voltage" in exc.get('name')
                and "megajoule" == exc.get('unit')
            ):
                exc['unit'] = "kilowatt hour"
                exc['amount'] /= 3.6
                exc['loc'] /= 3.6
            elif (
                'market for wastewater' in exc.get('name')
                and 'litre' == exc.get('unit')
            ):
                exc['unit'] = "cubic meter"
                exc['amount'] *= 0.001
                exc['loc'] *= 0.001
    return db

def change_in_ground_acts(db):
    """
    Move "in ground" from names to categories of biosphere
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if (
                    exc.get('type') == 'biosphere'
                    and "natural resource" in exc.get('categories')
                    and "in ground" in exc.get('name')
            ):
                x = exc["name"].split(", in ground")
                exc['name'] = x[0]
                exc['categories'] = ('natural resource', 'in ground')
    return db

def change_in_ground_categories_acts(db):
    """
    Move "in ground" from names to categories of biosphere
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if (
                    exc.get('type') == 'biosphere'
                    and "in ground" in exc.get('name')
                    and ('natural resource',) == exc.get('categories') #difference to function above
            ):
                x = exc["name"].split(", in ground")
                exc['name'] = x[0]
                exc['categories'] = ('natural resource', 'in ground')
    return db

# change names of unlinked containing "water"
def change_water_acts(db):
    """
    Change names and categories of water-related biosphere exchanges to match ecoinvent.
    "Water, rain" cannot be changed to "Water, unspecified natural origin" because otherwise rain would be calculated as irrigation. Leaving it unchanged will lead to its omission.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if exc.get('type') == 'biosphere' and "Water, " in exc.get('name'):
                x = exc['name'].split(", ")
                exc_name = f"{x[0]}, {x[1]}"
                if "Water, cooling" in exc_name:
                    exc['name'] = 'Water, cooling, unspecified natural origin'
                    exc['categories'] = ('natural resource', 'in water')
                    if exc['unit'] == "kilogram":
                        exc['amount'] /= 1000
                        exc['unit'] = 'cubic meter'
                elif "Water, turbine use" in exc_name:
                    exc['name'] = 'Water, turbine use, unspecified natural origin'
                    exc['categories'] = ('natural resource', 'in water')
                elif "Water, river" in exc_name or "Water, lake" in exc_name:
                    exc['name'] = exc_name
                    exc['categories'] = ('natural resource', 'in water')
                elif "Water, well" in exc_name:
                    exc['name'] = 'Water, well, in ground'
                    exc['categories'] = ('natural resource', 'in water')
                elif "Water, salt" in exc_name:
                    exc['name'] = 'Water, salt, ocean'
                    exc['categories'] = ('natural resource', 'in water')
                elif "Water" in exc_name and ("air","stratosphere") == exc.get("categories"):
                    exc["name"] = "Water, in air"
                    exc["categories"] = ("natural resource", "in air")
                elif exc_name in ['Water, BR-Mid-western grid',
                                  'Water, BR-South-eastern grid',
                                  'Water, Europe without Austria',
                                  'Water, Europe without Switzerland and Austria',
                                  'Water, RER w/o RU',
                                  'Water, unspecified natural origin',
                                  'Water, fresh']:
                    exc['name'] = 'Water, unspecified natural origin'
                    exc['categories'] = ('natural resource', 'in water')
                    if exc['unit'] == "litre":
                        exc['amount'] /= 1000
                        exc['unit'] = 'cubic meter'
    return db

def change_nitrogen_acts(db):
    """
    Change names and categories of nitrogen-related biosphere exchanges to match ecoinvent.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if exc.get('type') == 'biosphere':
                if (
                        "Nitrogen, atmospheric" in exc.get('name')
                        or "Nitrogen, total" in exc.get('name')
                ):
                    exc['name'] = "Nitrogen"
                elif (
                        "Nitrogen dioxide" in exc.get('name')
                        and exc.get('categories') == ('water', 'ground-')
                ):
                    exc['name'] = "Nitrogen dioxide"
                    exc['categories'] = ('water', 'surface water')
                elif (
                        "Nitrogen monoxide" in exc.get('name')
                        or "Nitrogen oxides" in exc.get('name')
                        or "Nitrogen dioxide" in exc.get('name')
                ):
                    exc['name'] = "Nitrogen oxides"
                elif (
                        "Nitrogen, NO" in exc.get('name')
                        or "Nitrogenous Matter (unspecified, as N)" in exc.get('name')
                ):
                    exc['name'] = "Nitrogen"
    return db

def change_nmvoc_acts(db):
    """
    Change NMVOC to VOC in names of biosphere exchanges to match ecoinvent, and remove ", unspecified origin" from the names of those exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if (
                    exc.get('type') == 'biosphere'
                    and ("NMVOC" in exc_name or "VOC" in exc_name)
                    and ", unspecified origin" in exc_name
            ):
                exc['name'] = exc["name"].removesuffix(", unspecified origin")
    return db

def change_remove_location_bio(db):
    """
    Remove locations from names of biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if (
                    exc.get('type') == 'biosphere'
                    and re.findall("(, [A-Z][A-Z])",exc_name)
            ):
                split_point = re.findall("(, [A-Z][A-Z])",exc_name)
                new_name = exc_name.split(split_point[0])[0]
                exc['name'] = new_name
    return db

def change_pm_acts(db):
    """
    Change names of biosphere exchanges related to particulate matter
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if (
                    exc.get('type') == 'biosphere'
                    and "Particulates" in exc_name
            ):
                exc['name'] = exc["name"].removeprefix("Particulates")
                exc["name"] = "Particulate Matter" + exc["name"]
    return db

# remove peat oxidation
def change_remove_peat_acts(db):
    """
    Modify biosphere exchanges related to peat oxidation.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if (
                    exc.get('type') == 'biosphere'
                    and ', peat oxidation' in exc.get('name')
            ):
                if "Methane" in exc.get('name') or "Carbon dioxide" in exc.get("name"):
                    x = exc_name.split(", ")
                    exc["name"] = x[0] + ", from soil or biomass stock"
                    exc['categories'] = ('air', 'non-urban air or from high stacks')
                else: 
                    x = exc_name.split(", ")
                    exc['name'] = x[0]
                    exc['categories'] = ('air', 'non-urban air or from high stacks')
    return db

def change_luc_acts(db):
    """
    Modify biosphere exchanges related to land use change.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if exc.get('type') == 'biosphere':
                if (
                        'land' not in exc.get('categories')
                        and ('Transformation,' in exc.get('name')
                             or 'Occupation,' in exc.get('name'))
                ):
                    exc['categories'] = ('natural resource', 'land')
                if (
                        'Transformation, to annual crop' in exc_name
                        or 'Transformation, to permanent crop' in exc_name
                        or  'Transformation, from annual crop' in exc_name
                        or 'Transformation, from permanent crop' in exc_name
                        or 'Occupation, permanent crop' in exc_name
                        or 'Occupation, annual crop' in exc_name
                ):
                    x = exc_name.split(", ")
                    exc['name'] = f"{x[0]}, {x[1]}"
                elif 'Transformation, from forest, extensive' in exc_name:
                    x = exc_name.split(", ")
                    exc['name'] = f"{x[0]}, {x[1]}, {x[2]}"
                elif 'Transformation, to grassland/pasture/meadow' in exc_name:
                    exc["name"] = "Transformation, to grassland, natural, for livestock grazing"
                elif 'Transformation, from grassland/pasture/meadow' in exc["name"]:
                    exc["name"] = "Transformation, from grassland, natural, for livestock grazing"
                elif 'Occupation, grassland/pasture/meadow' in exc["name"]:
                    exc["name"] ="Occupation, grassland, natural, for livestock grazing"
                    
    return db

def change_energy_acts(db):
    """
    Modify biosphere exchanges related to natural energy sources.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if exc.get('type') == 'biosphere':
                if (
                        'Energy, potential (in hydropower reservoir), converted' == exc_name
                        or 'Energy, from hydro power' == exc_name
                ):
                    exc['categories'] = ('natural resource', 'in water')
                    exc['name'] = 'Energy, potential (in hydropower reservoir), converted'
                elif 'Energy, from biomass' == exc_name:
                    exc['categories'] = ('natural resource', 'biotic')
                    exc['name'] = 'Energy, gross calorific value, in biomass'
                elif 'Energy, from wood' == exc_name:
                    exc['categories'] = ('natural resource', 'biotic')
                    exc['name'] = 'Energy, gross calorific value, in biomass, primary forest'
    return db

def change_add_elements_categories_acts(db, soil_check_list, water_check_list, air_check_list):
    """
    Add specifications to categories of biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if exc.get('type') == 'biosphere':
                if (
                        ('soil',) == exc.get('categories')
                        and exc.get('name') in soil_check_list
                ):
                    exc['categories'] = ('soil', 'agricultural')
                elif (
                        ('water',) == exc.get('categories')
                        and exc.get('name') in water_check_list
                ):
                    exc['categories'] = ('water', 'surface water')
                elif (
                        ('air',) == exc.get('categories')
                        and exc.get('name') in air_check_list
                ):
                    exc['categories'] = ('air', 'non-urban air or from high stacks')
    return db

def change_remove_elements_categories(db, chemicals_checklist_remove_specific_category):
    """
    Remove specifications from categories of biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if exc.get('type') == 'biosphere':
                if (
                        exc.get("name") in chemicals_checklist_remove_specific_category
                ):
                    
                    exc["categories"] = exc["categories"][0]

    return db

def change_to_soil_agricultural_categories(db, chemicals_checklist_soil_agricultural):
    """
    Change categories of certain biosphere exchanges from "soil" to "soil, agricultural".
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if exc.get('type') == 'biosphere':
                if (
                        exc.get("name") in chemicals_checklist_soil_agricultural
                ):
                    exc["categories"] = ('soil', 'agricultural')

    return db


def change_categories_bio_acts(db):
    """
    Change categories of remaining biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if exc.get('type') == 'biosphere':
                if (
                        'Magnesium, 0.13% in water' == exc.get('name')
                        and ('natural resource', 'in ground') == exc.get('categories')
                ):
                    exc['categories'] = ('natural resource', 'in water')
                elif (
                        'Wood, soft, standing' == exc.get('name')
                        and ('natural resource', 'in ground') == exc.get('categories')
                ):
                    exc['categories'] = ('natural resource', 'biotic')
                elif (
                        'Fish' in exc.get('name')
                        and ('natural resource', 'in water') == exc.get('categories')
                ):
                    exc['categories'] = ('natural resource', 'biotic')
                elif (
                        'Methane' == exc.get('name')
                        and ('air',) == exc.get('categories')
                ):
                    exc['categories'] = ('air', 'urban air close to ground')
                elif (
                        'Phosphorus' == exc.get('name')
                        and ('natural resource',) == exc.get('categories')
                ):
                    exc['categories'] = ('natural resource', 'in ground')
                    exc['name'] = 'Phosphorus, in ground'
                elif (
                        'Pyraclostrobin (prop)' == exc.get('name')
                        and 'water' in exc.get('categories')
                ):
                    exc['name'] = 'Pyraclostrobin'
                elif (
                        'Sylvite, 25 % in sylvinite, in ground' == exc.get('name')
                        and ('natural resource',) == exc.get('categories')
                ):
                    exc['categories'] = ('natural resource', 'in ground')
                elif (
                        'Hydrochloric acid' == exc.get('name')
                        and 'water' in exc.get('categories')
                ):
                    exc['categories'] = ('water',)
                elif (
                        exc.get('name') in ['Nitrate', 'Chlorine', 'PAH, polycyclic aromatic hydrocarbons',
                                            'Sulfate']
                        and 'soil' in exc.get('categories')
                ):
                    exc['categories'] = ('soil',)
                elif (
                        exc.get('name') in ['Azoxystrobin', 'Metribuzin', 'Diquat dibromide',
                                            'Chlorpyrifos', 'Imidacloprid']
                        and 'water' in exc.get('categories')
                ):
                    exc['categories'] = ('water', 'ground-')
                elif (
                        "Oxygen" in exc.get('name')
                         and "natural resource" in exc.get("categories")
                ):
                    exc["categories"] = ("natural resource", "in air")
                elif (
                        "industrial" in exc.get("categories")
                ):
                    exc["categories"] = ("soil",)
                elif (
                        "Peat" in exc.get("name")
                        and ('natural resource', 'in ground') == exc.get("categories")
                ):
                    exc["categories"] = ('natural resource', 'biotic')
                elif (
                        "Energy, gross calorific value, in biomass" in exc.get("name")
                        and ('natural resource',) == exc.get("categories")
                ):
                    exc["categories"] = ('natural resource', 'biotic')
                elif (
                        "Osmium" in exc.get("name")
                        and ('natural resource',) == exc.get("categories")
                ):
                    exc["categories"] = ('natural resource', 'in ground')
                
    return db

def change_stratosphere(db):
    """"
    Change category of biosphere flows from "stratosphere" to "lower stratosphere + upper troposphere".
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if exc.get('type') == 'biosphere':
                if exc.get("categories") == ('air', 'stratosphere'):
                    exc["categories"] = ('air', 'lower stratosphere + upper troposphere')
    return db

def change_percentages(db):
    """
    Remove percentages from names of biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if exc.get('type') == 'biosphere':
                if "%" in exc_name:
                    x = exc_name.split(", ")
                    exc["name"] = x[0]
    return db

def change_radioactive_unit(db):
    """
    Change unit of biosphere exchanges related to radioactive substances to "kilo Becquerel".
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            if exc.get('type') == 'biosphere':
                if act.get("name") in ["Tellurium-123",
                                        "Lead-210",
                                        "Radium-228",
                                        "Manganese-55",
                                        "Radium-226",
                                        "Americium-241",
                                        "Zirconium-95",
                                        "Uranium-234",
                                        "Plutonium-alpha",
                                        "Iodine-129",
                                        "Strontium-90",
                                        "Thorium-230",
                                        "Uranium-235",
                                        "Uranium-238",
                                        "Technetium-99",
                                        "Radium-228"
                                        "Radioactive species, Nuclides, unspecified"]:
                    exc["unit"] = "kilo Becquerel"
    return db

def change_methane_flows(db):
    """
    Modify names related to methane biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if exc.get('type') == 'biosphere':
                if (exc_name == "Methane"
                    and "air" in exc.get("categories")
                ):
                    exc["name"] = "Methane, non-fossil"
                elif ("Methane" in exc_name
                      and "," in exc_name
                      and "fossil" not in exc_name
                      and "from soil or biomass stock" not in exc_name
                ):
                    x = exc_name.split(", ")
                    x1 = x[1].capitalize()
                    x1 = x1.removesuffix("-")
                    x0 = x[0].lower()
                    exc["name"] = x1 + x0

    return db

def change_chemical_flows(db):
    """
    Modify names of certain chemical biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if exc.get('type') == 'biosphere':
                if (("Ethane" in exc_name
                    or "Benzene" in exc_name
                    or "Chlorosilane" in exc_name
                    or "Phenol" in exc_name
                    or "Ethene" in exc_name
                    or "Toluene" in exc_name
                    or "Cyclopentane" in exc_name
                    or "Chlorosilane" in exc_name
                    or "Propane" in exc_name
                    or "Chrysene" in exc_name
                    or "Phthalate" in exc_name
                    or "Naphthalene" in exc_name
                    or "Butane" in exc_name
                    or "Fluorene" in exc_name)
                    and ", " in exc_name
                ):
                    x = exc_name.split(", ")
                    x1 = x[1].capitalize()
                    x1 = x1.removesuffix("-")
                    x0 = x[0].lower()
                    exc["name"] = x1 + x0

    return db

def change_potassium(db):
    """
    Modify names and categories of potassium-related biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if exc.get('type') == 'biosphere':
                if ((exc_name == "Potassium"
                      or exc_name == "Potassium, ion")
                      and "natural resource" in exc.get("categories")
                ):
                    exc["categories"] = ('natural resource', 'in ground')
                elif ((exc_name == "Potassium"
                      or exc_name == "Potassium, ion")
                      and "natural resource" not in exc.get("categories")
                ):
                    exc["name"] = "Potassium I"

    return db

def change_cadmium_chromium_lithium_zinc(db):
    """
    Modify names of cadmium, chromium, lithium, and zinc biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if exc.get('type') == 'biosphere':
                if (exc_name == "Cadmium, ion"
                      and "water" in exc.get("categories")
                ):
                    exc["name"] = ("Cadmium II")
                if (exc_name == "Chromium, ion"
                      and "water" in exc.get("categories")
                ):
                    exc["name"] = ("Chromium III")
                if (exc_name == "Lithium, ion"
                      and "water" in exc.get("categories")
                ):
                    exc["name"] = ("Lithium I")
                if (exc_name == "Zinc, ion"
                      and "water" in exc.get("categories")
                ):
                    exc["name"] = ("Zinc II")
    return db

def change_rest(db):
    """
    Modifications to various biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if exc.get('type') == 'biosphere':
                if (exc_name == "Dichlorobenzene"
                      and exc.get("categories") == ("air","non-urban air or from high stacks")
                ):
                    exc["name"] = ("o-Dichlorobenzene")
                if (exc_name == "1,2-dichloroethane"
                      and exc.get("categories") == ("air","non-urban air or from high stacks")
                ):
                    exc["name"] = ("Dichloroethane")
                    exc["categories"] = ("air",)
                if (exc_name == "Sylvite"
                      and "natural resource" in exc.get("categories")
                ):
                    exc["categories"] = ("natural resource","in ground")
                if (exc_name == "Benzo(a)anthracene"
                      and "air" in exc.get("categories")
                ):
                    exc["categories"] = ("are","lower stratosphere + upper stratosphere")
                if (exc_name == "Fish, pelagic, in ocean"
                      and "natural resource" in exc.get("categories")
                ):
                    exc["categories"] = ("natural resource","biotic")
                if (exc_name == "o-dichlorobenzene"
                      and exc.get("categories") == ("soil","agricultural")
                ):
                    exc["name"] = "o-Dichlorobenzene"
    return db

def change_minerals(db):
    """
    Modify categories of mineral-related biosphere exchanges.
    """

    for act in db.data:
        for exc in act.get('exchanges'):
            exc_name = exc.get('name')
            if exc.get('type') == 'biosphere':
                if ((exc_name == "Aluminium"
                    or exc_name == "Antimony"
                    or exc_name == "Arsenic V"
                    or exc_name == "Barium"
                    or exc_name == "Beryllium"
                    or exc_name == "Cadmium"
                    or exc_name == "Calcium"
                    or exc_name == "Chromium"
                    or exc_name == "Cobalt"
                    or exc_name == "Copper"
                    or exc_name == "Iron"
                    or exc_name == "Lead"
                    or exc_name == "lithium"
                    or exc_name == "Manganese"
                    or exc_name == "Mercury"
                    or exc_name == "Molybdenum"
                    or exc_name == "Nickel"
                    or exc_name == "Nickel, ion"
                    or exc_name == "Rhodium"
                    or exc_name == "Selenium"
                    or exc_name == "Silver"
                    or exc_name == "Sodium"
                    or exc_name == "Strontium"
                    or exc_name == "Thallium"
                    or exc_name == "Tin"
                    or exc_name == "Titanium"
                    or exc_name == "Vanadium"
                    or exc_name == "Zinc"
                    or exc_name == "Palladium"
                    or exc_name == "Chromium IV"
                    or exc_name == "Calcium, ion"
                    or exc_name == "Sodium, ion"
                    or exc_name == "Aluminium, ion"
                    or exc_name == "Ammonium, ion"
                    or exc_name == "Silver, ion"
                    or exc_name == "Cesium"
                    or exc_name == "Vanadium, ion"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium")
                    and "natural resource" in exc.get("categories")
                ):
                    exc["categories"] = ('natural resource', 'in ground')
                elif ((exc_name == "Aluminium"
                    or exc_name == "Antimony"
                    or exc_name == "Arsenic V"
                    or exc_name == "Barium"
                    or exc_name == "Beryllium"
                    or exc_name == "Cadmium"
                    or exc_name == "Calcium"
                    or exc_name == "Chromium"
                    or exc_name == "Cobalt"
                    or exc_name == "Copper"
                    or exc_name == "Iron"
                    or exc_name == "Lead"
                    or exc_name == "lithium"
                    or exc_name == "Manganese"
                    or exc_name == "Mercury"
                    or exc_name == "Molybdenum"
                    or exc_name == "Nickel"
                    or exc_name == "Nickel, ion"
                    or exc_name == "Rhodium"
                    or exc_name == "Selenium"
                    or exc_name == "Silver"
                    or exc_name == "Sodium"
                    or exc_name == "Strontium"
                    or exc_name == "Thallium"
                    or exc_name == "Tin"
                    or exc_name == "Titanium"
                    or exc_name == "Vanadium"
                    or exc_name == "Zinc"
                    or exc_name == "Palladium"
                    or exc_name == "Chromium IV"
                    or exc_name == "Calcium, ion"
                    or exc_name == "Sodium, ion"
                    or exc_name == "Aluminium, ion"
                    or exc_name == "Ammonium, ion"
                    or exc_name == "Silver, ion"
                    or exc_name == "Cesium"
                    or exc_name == "Vanadium, ion"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium"
                    or exc_name == "Palladium")
                    and "natural resource" not in exc.get("categories")
                ):
                    exc["name"] = exc_name + " - new"

    return db

def write_unlinked_biosphere(db):
    """
    Write unlinked biosphere flows (with biosphere database from ecoinvent) to a new biosphere database.
    """

    ag_bio_name = "biosphere agrifootprint unlinked"
    try:
        del bd.databases[ag_bio_name]
    except:
        pass
    bd.Database(ag_bio_name).register()
    db.add_unlinked_flows_to_biosphere_database(ag_bio_name)

def update_recipe(name_db, name_bio):
    """
    Update ReCiPe methods by adding new CFs related to the agrifootprint datasets, using the unlinked biosphere database to find matches for the new CFs.
    """

    bio_unlinked_db = bd.Database(name_db)
    bio_db = bd.Database(name_bio)

    bio_keys = {f.key for f in bio_db}

    path = "databases/agrifootprint_6_3_all_allocations_LCIA_method_recipe2016_midpoint_H.csv"

    recipe_agrifootprint = bi.SimaProLCIACSVImporter(
        filepath=path,
        delimiter=";"
    )

    name_mapping = {
        'Global warming': 'climate change no LT',
        'Human carcinogenic toxicity': 'human toxicity: carcinogenic no LT',
        'Ionizing radiation': 'ionising radiation no LT',
        'Freshwater ecotoxicity': 'ecotoxicity: freshwater no LT',
        'Terrestrial ecotoxicity': 'ecotoxicity: terrestrial no LT',
        'Water consumption': 'water use no LT',
        'Fossil resource scarcity': 'energy resources: non-renewable, fossil no LT',
        'Marine ecotoxicity': 'ecotoxicity: marine no LT',
        'Human non-carcinogenic toxicity': 'human toxicity: non-carcinogenic no LT',
        'Mineral resource scarcity': 'material resources: metals/minerals no LT',
        'Ozone formation, Human health': 'photochemical oxidant formation: human health no LT',
        'Marine eutrophication': 'eutrophication: marine no LT',
        'Land use': 'land use no LT',
        'Freshwater eutrophication': 'eutrophication: freshwater no LT',
        'Stratospheric ozone depletion': 'ozone depletion no LT',
        'Fine particulate matter formation': 'particulate matter formation no LT',
        'Ozone formation, Terrestrial ecosystems': 'photochemical oxidant formation: terrestrial ecosystems no LT',
        'Terrestrial acidification': 'acidification: terrestrial no LT'
    }

    for method in recipe_agrifootprint.data:
        old_name = method["name"]
        second_part = old_name[1]  # the impact category
        method["name"] = (old_name[0], name_mapping[second_part])

    recipe_impact_categories = [m for m in bd.methods if "ReCiPe" in str(m) and "midpoint" in str(m) and "(H)" in str(m) and "no LT" in str(m)]

    agrifootprint_lookup = {
        method["name"][1]: method for method in recipe_agrifootprint.data
    }

    biosphere_lookup = {
        (
            f["name"].lower().strip(),
            tuple(c.lower().strip() for c in f["categories"] if c)
        ): f
        for f in bio_unlinked_db
    }

    for original_impact_category in recipe_impact_categories:
        print(f'Modifying {original_impact_category}')
        method = bd.Method(original_impact_category)
        method_data = method.load()
        print(len(method_data), "CFs in method before cleaning")

        cleaned_method_data = []
        for row, amount, *rest in method_data:
            if isinstance(row, tuple):
                # Already a key
                try:
                    bd.get_activity(row)
                    cleaned_method_data.append((row, amount))
                except:
                    continue
            else:
                # Legacy internal ID
                try:
                    ad = ActivityDataset.get(ActivityDataset.id == row)
                    key = (ad.database, ad.code)
                    if key in bio_keys:
                        cleaned_method_data.append((key, amount))
                except Exception:
                    # orphaned CF → drop
                    continue

        print(len(cleaned_method_data), "CFs in method before addition")
        
        name = original_impact_category[2]
        agrifootprint_impact_category_selected = agrifootprint_lookup.get(name)
        
        if not agrifootprint_impact_category_selected:
            print("⚠️ No matching Agrifootprint category found")
            continue

        lcia_new_lookup = {
            (exc["name"].lower().strip(), tuple(cat.lower().strip() for cat in exc["categories"] if cat)): exc
            for exc in agrifootprint_impact_category_selected["exchanges"]
        }
        
        existing_keys = {t[0] for t in cleaned_method_data}

        for lookup_key, flow in biosphere_lookup.items():
            if lookup_key in lcia_new_lookup and flow.key not in existing_keys:
                print(f"✅ Match: {flow['name']} — {flow['categories']}")
                flow_tuple = (flow.key, lcia_new_lookup[lookup_key]["amount"])
                cleaned_method_data.append(flow_tuple)
        
        method.write(cleaned_method_data)
        print(len(method.load()), "CFs after adding")


def import_agrifootprint(ei_name,bio_name):
    """
    Main function to import the Agrifootprint 6.3 all allocations database, apply necessary transformations to the datasets and exchanges,
    match it with ecoinvent and the biosphere database, and write the new database.
    """


    af_path = "databases/agrifootprint_6_3_all_allocations.csv"
    af_name = "agrifootprint 6.3 all allocations"
    bio3 = bd.Database("ecoinvent-3.11-biosphere")
    if af_name in bd.databases:
            print(f'{af_name} is already imported.')
    else:
        print(f'start importing {af_name}.')
        af = bi.SimaProCSVImporter(
            filepath=af_path,
            name=af_name,
            delimiter=";"
        )
        
        migration_name = "agrifootprint-6-names"
        with resources.open_text("Data.Agrifootprint_db_import", "Agrifootprint_6_economic_new.json") as f:
            bi.Migration(migration_name).write(
                json.load(f),
                "Change names of agrifootprint activities",
            )

        soil_agri_list = [act['name'] for act in bio3 if "agricultural" in act['categories']]
        soil_list = [act['name'] for act in bio3 if ('soil',) == act['categories']]
        soil_check_list = [x for x in soil_agri_list if x not in soil_list]
        water_surface_list = [act['name'] for act in bio3 if "surface water" in act['categories']]
        water_list = [act['name'] for act in bio3 if ('water',) == act['categories']]
        water_check_list = [x for x in water_surface_list if x not in water_list]
        air_high_list = [act['name'] for act in bio3 if "non-urban air or from high stacks" in act['categories']]
        air_list = [act['name'] for act in bio3 if ('air',) == act['categories']]
        air_check_list = [x for x in air_high_list if x not in air_list]
        
        af = change_ei_name(af)
        af = change_remaining_techno_acts(af)

        strategies = [
            normalize_units,
            update_ecoinvent_locations,
            assign_only_product_as_production,
            drop_unspecified_subcategories,
            sp_allocate_products,
            fix_zero_allocation_products,
            split_simapro_name_geo,
            strip_biosphere_exc_locations,
            functools.partial(migrate_datasets, migration="default-units"),
            functools.partial(migrate_exchanges, migration="default-units"),
            functools.partial(set_code_by_activity_hash, overwrite=True),
            link_technosphere_based_on_name_unit_location,
            change_electricity_unit_mj_to_kwh,
            set_lognormal_loc_value_uncertainty_safe,
            normalize_biosphere_categories,
            normalize_simapro_biosphere_categories,
            normalize_biosphere_names,
            normalize_simapro_biosphere_names,
            functools.partial(migrate_exchanges, migration="simapro-water"),
            fix_localized_water_flows,
            functools.partial(
                    link_iterable_by_fields,
                    other=Database(bio3 or config.biosphere),
                    kind="biosphere",
                ),
            convert_activity_parameters_to_list
        ]

        af.apply_strategies(strategies=strategies)

        af = add_af_location(af)
        af = unit_exchange_acts(af)
        af.match_database(ei_name, fields=("name", "unit", "location"))
        af.match_database(bio_name, fields=("name", "unit", "categories"))
        af = change_percentages(af)
        af = change_chemical_flows(af)
        af = change_minerals(af)
        af.migrate(migration_name)
        af = change_in_ground_acts(af)
        af = change_in_ground_categories_acts(af)
        af = change_water_acts(af)
        af = change_nitrogen_acts(af)
        af = change_nmvoc_acts(af)
        af = change_remove_location_bio(af)
        af = change_pm_acts(af)
        af = change_remove_peat_acts(af)
        af = change_luc_acts(af)
        af = change_energy_acts(af)
        af = change_add_elements_categories_acts(af, soil_check_list, water_check_list, air_check_list)
        af = change_categories_bio_acts(af)
        af = change_stratosphere(af)
        af = change_radioactive_unit(af)
        af = change_methane_flows(af)
        af = change_potassium(af)
        af = change_cadmium_chromium_lithium_zinc(af)
        af = change_rest(af)

        #af.add_unlinked_flows_to_biosphere_database(bio_name)
        af.match_database(bio_name, fields=("name", "unit", "categories"))
        af.statistics()

        write_unlinked_biosphere(af)
        print("Create new biosphere database for unlinked flows.")
        af.match_database("biosphere agrifootprint unlinked", fields=("name", "unit", "categories"))
        
        af.drop_unlinked(i_am_reckless=True)
        af.write_database()

        print("Update LCIA recipe 2016 midpoint H no LT method to cover unlinked biosphere flows.")
        #update_recipe("ecoinvent-3.11-biosphere", "ecoinvent-3.11-biosphere")
        update_recipe("biosphere agrifootprint unlinked","ecoinvent-3.11-biosphere")
    
def clean_agrifootprint():
    """
    Removes all activities using mass- and energy-based allocation.
    Cleanes names of activities, reference products, and exchanges by removing {location} Economic, U - location suffixes.
    """

    if "agrifootprint 6.3 economic" in bd.databases:
        print(f'agrifootprint 6.3 economic has already been extracted.')
    else:
        print("Extracting datasets using economic allocation from agrifootptrint 6.3 all allocations database.")
        afdb_original = wurst.extract_brightway2_databases("agrifootprint 6.3 all allocations")

        af_datasets_economic_allocation = list(ws.get_many(afdb_original, 
            ws.contains("name", "Economic")
        ))
        for ds in af_datasets_economic_allocation:
            ds["name"] = ds["name"].split(" {")[0]
            ds["reference product"] = ds["reference product"].split(" {")[0]
            ds["database"] = "agrifootprint 6.3 economic"
            for exc in ds["exchanges"]:
                exc["name"] = exc["name"].split(" {")[0]
                if "product" in exc and isinstance(exc["product"], str):
                    exc["product"] = exc["product"].split(" {")[0]
        
        wurst.write_brightway2_database(af_datasets_economic_allocation, "agrifootprint 6.3 economic")