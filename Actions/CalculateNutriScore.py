import pandas as pd
import numpy as np

class CalculateNutriScore:

    def __init__(self):
        """
        Initialize the CalculateNutriScore action.
        Loads food category data from a CSV file.
        """
        
        self.food_category = pd.read_csv("Data/nutri_score/food_category.csv", sep=None, engine="python", encoding="utf-8-sig")

    def run(self, product, return_value=False):
        """
        Calculate the Nutri-Score (original version until 2023) for a given product based on its nutritional information and ingredients.
        Parameters:
        - product: An object containing the product's nutritional information and ingredients.
        - return_value: If True, returns the calculated Nutri-Score instead of saving it in the product object.
        """

        energy_score = self.calculate_energy_score(product.energy)
        saturated_fat_score = self.calculate_saturated_fat_score(product.saturated_fat)
        sugar_score = self.calculate_sugar_score(product.sugar)
        sodium_score = self.calculate_sodium_score(product.salt)
        protein_score = self.calculate_protein_score(product.protein)
        fiber_score = self.calculate_fiber_score(product.fiber)
        category_score = self.get_category_score(product.ingredients_quantified)
        
        negative_score = np.nansum([energy_score, saturated_fat_score, sugar_score, sodium_score])
        if negative_score >= 11 and category_score < 5:
            if return_value:
                return negative_score - np.nansum([category_score, fiber_score])
            else:
                product.nutri_score = negative_score - np.nansum([category_score, fiber_score])
        else: #only if negative scores are below 11 or category score is 5 and higher protein score is added to the positive scores
            if return_value:
                return negative_score - np.nansum([category_score, fiber_score, protein_score])
            else:
                product.nutri_score = negative_score - np.nansum([category_score, fiber_score, protein_score])

    def calculate_energy_score(self, energy_kcal) -> int:
        """
        Calculate the energy score based on the energy content in kcal per 100g and the provided Nutri-Score thresholds.
        """

        thresholds = [335, 670, 1005, 1340, 1675, 2010, 2345, 2680, 3015, 3350]
        energy_kj = energy_kcal * 4.184

        return sum(energy_kj >= t for t in thresholds)
    
    def calculate_saturated_fat_score(self, saturated_fat_g_100g) -> int:
        """
        Calculate the saturated fat score based on the saturated fat content in grams per 100g and the provided Nutri-Score thresholds.
        """

        thresholds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

        return sum(saturated_fat_g_100g >= t for t in thresholds)

    def calculate_sugar_score(self, sugar_g_100g) -> int:
        """
        Calculate the sugar score based on the sugar content in grams per 100g and the provided Nutri-Score thresholds.
        """

        thresholds = [4.5, 9, 13.5, 18, 22.5, 27, 31, 36, 40, 45]

        return sum(sugar_g_100g >= t for t in thresholds)
    
    def calculate_sodium_score(self, salt_g_100g) -> int:
        """
        Calculate the sodium score based on the salt content in grams per 100g and the provided Nutri-Score thresholds.
        """

        sodium_g_100g = salt_g_100g * 0.4
        thresholds = [0.09, 0.18, 0.27, 0.36, 0.45, 0.54, 0.63, 0.72, 0.81, 0.9]

        return sum(sodium_g_100g >= t for t in thresholds)
    
    def calculate_protein_score(self, protein_g_100g) -> int:
        """
        Calculate the protein score based on the protein content in grams per 100g and the provided Nutri-Score thresholds.
        """

        thresholds = [1.6, 3.2, 4.8, 6.4, 8.0]

        return sum(protein_g_100g >= t for t in thresholds)
    
    def calculate_fiber_score(self, fiber_g_100g) -> int:
        """
        Calculate the fiber score based on the fiber content in grams per 100g and the provided Nutri-Score thresholds.
        """

        thresholds = [0.9, 1.9, 2.8, 3.7, 4.7]

        return sum(fiber_g_100g >= t for t in thresholds)
    
    def get_category_score(self, ingredients_quantified) -> int:
        """
        Calculate the category score based on the share of beneficial ingredients in the product's ingredient list.
        """

        sum_ingredients = 0
        for ingredient in ingredients_quantified:
            if ingredient[0].lower() not in list(self.food_category["ingredient_name"]):
                print(ingredient[0])
            category = self.food_category[self.food_category["ingredient_name"] == ingredient[0].lower()]["category"].iloc[0]
            if category == "Concentrated":
                sum_ingredients += ingredient[1] * 2
            elif isinstance(category, (int, float)) and not np.isnan(category):
                sum_ingredients += ingredient[1]
        
        share_beneficial_ingredients = 0
        for ingredient in ingredients_quantified:
            category = self.food_category[self.food_category["ingredient_name"] == ingredient[0].lower()]["category"].iloc[0]
            if category == "Concentrated":
                share_beneficial_ingredients += ingredient[1] * 2 / sum_ingredients
            elif isinstance(category, (int, float)) and not np.isnan(category):
                share_beneficial_ingredients += ingredient[1] / sum_ingredients
            
        if share_beneficial_ingredients >= 0.8:
            return 5
        elif share_beneficial_ingredients >= 0.6:
            return 2
        elif share_beneficial_ingredients >= 0.4:
            return 1
        else:
            return 0