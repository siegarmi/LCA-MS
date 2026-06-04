import pandas as pd

def get_country_match_df():
    df_country = pd.read_csv("Data/regionalization_setup/Country.csv", sep=None, engine="python", encoding="utf-8-sig")
    df_country.loc[df_country.Country == "Namibia", "ISO2"] = "NA"
    return df_country

def get_lca_db_locations():
    df_loc = pd.read_csv("Data/regionalization_setup/cf_aware_processed.csv", encoding="latin1",sep=";")
    df_loc = df_loc.drop("Column1", axis=1)
    df_loc = df_loc.map(lambda x: x.replace('__', ',') if isinstance(x, str) else x)
    df_country = get_country_match_df()
    afdb_region_list = list(df_country.AFDB_region.unique())
    image_region_list = list(df_country.IMAGE_region.unique())
    df_loc = df_loc.fillna('NA')
    loc_list = df_loc['Location'].to_list()
    append_list_afdb = [x for x in afdb_region_list if (x not in loc_list) and (pd.isnull(x) == False)]
    loc_list = loc_list + append_list_afdb
    append_list_image = [x for x in image_region_list if (x not in loc_list) and (pd.isnull(x) == False)]
    loc_list = loc_list + append_list_image
    return loc_list