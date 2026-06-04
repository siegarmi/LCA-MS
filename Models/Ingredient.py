from typing import List, Optional, Set, Any
import pandas as pd
import re

class Ingredient:
    """
    Represents an ingredient, which may have sub-ingredients (composite).
    """

    def __init__(self, name: str, ingredients: Optional[List["Ingredient"]], amount: Optional[Any], parent: Optional[List[str]], ordered: bool = True):
        """
        Initialize an Ingredient instance.
        """
        self.name: str = name
        self.ingredients: Optional[List["Ingredient"]] = ingredients
        self.amounts: Optional[Any] = amount
        self.parent: Optional[List[str]] = parent
        self.ordered: bool = ordered
        self.origin: Optional[Any] = None

    def add_oil_fiber_starch_specification(self, specifier: str) -> None:
        """
        Recursively add a specifier to sub-ingredients if needed.
        """
        if (
            specifier in self.name.lower()
            and self.ingredients
            and "based" not in self.name.lower()
            and "protein" not in self.name.lower()
        ):
            for sub_ingredient in self.ingredients:
                if specifier not in sub_ingredient.name.lower():
                    sub_ingredient.name += f" {specifier}"

        for sub_ingredient in self.ingredients:
            if (
                specifier in sub_ingredient.name.lower()
                and sub_ingredient.ingredients
                and "based" not in sub_ingredient.name.lower()
                and "protein" not in sub_ingredient.name.lower()
            ):
                sub_ingredient.add_oil_fiber_starch_specification(specifier)
    
    def harmonize_names(self, name_migration: pd.DataFrame, used_old: Set[int]) -> None:
        """
        Harmonize ingredient names using a migration table.
        """

        old_names = name_migration["Old name"].str.strip().str.lower().tolist()
        final_names = name_migration["Final name"].str.strip().str.lower().tolist()

        name_clean = re.sub(r"\s+", " ", self.name.replace('\u200b', '')).strip().lower()

        if name_clean in old_names:
            index = old_names.index(name_clean)
            self.name = final_names[index]
            used_old.add(index)
        if self.ingredients:
            for sub_ingredient in self.ingredients:
                sub_ingredient.harmonize_names(name_migration, used_old)

    def get_unique_ingredients(self, unique_ingredients: Set[str]) -> None:
        """
        Recursively collect unique ingredient names.
        """
        unique_ingredients.add(self.name)
        if self.ingredients:
            for sub_ingredient in self.ingredients:
                sub_ingredient.get_unique_ingredients(unique_ingredients)
    
    def aggregate_composites(self) -> None:
        """
        Aggregate composite ingredients based on their type.
        """
        if "tofu" in self.name:
            self.aggregate_tofu()
        elif "tempeh" in self.name or "soy sauce" in self.name or "cheese" in self.name:
            self.ingredients = []

        if self.ingredients:
            for sub_ingredient in self.ingredients:
                sub_ingredient.aggregate_composites()

    def aggregate_tofu(self) -> None:
        """
        Aggregate tofu sub-ingredients into tofu types.
        """
        if any(sub_ingredient.name == "magnesium chloride" for sub_ingredient in self.ingredients) and any(sub_ingredient.name == "calcium sulphate" for sub_ingredient in self.ingredients):
            self.name = "tofu multi-coagulant"
        elif any(sub_ingredient.name == "magnesium chloride" for sub_ingredient in self.ingredients) or any(sub_ingredient.name == "nigari" for sub_ingredient in self.ingredients):
            self.name = "tofu nigari"
        elif any(sub_ingredient.name == "calcium sulphate" for sub_ingredient in self.ingredients):
            self.name = "tofu calcium sulphate"
        else:
            self.name = "tofu average"
        self.ingredients = []

    def split_rehydrated_and_protein_ingredients_in_components(self, rehydrated_and_protein_ingredients: List[str]) -> None:
        """
        Recursively split rehydrated and protein ingredients into components.
        """
        if self.ingredients:
            for sub_ingredient in self.ingredients:
                sub_ingredient.split_rehydrated_and_protein_ingredients_in_components(rehydrated_and_protein_ingredients)
        elif self.name in rehydrated_and_protein_ingredients:
            self.split()
    
    def split(self) -> None:
        """
        Split the ingredient into its components based on its name.
        """
        name_lower = self.name.lower()

        if name_lower == "pea extract":
            self.ingredients = [
                Ingredient("water", [], 0.0, self.name, ordered = False),
                Ingredient("pea flour", [], 0.0, self.name, ordered = False)
            ]
            self.ordered = False
            return

        contains_pea_soy_faba = any(x in name_lower for x in ["pea", "soy", "faba bean"])
        contains_hydrated = "hydrated" in name_lower and "dehydrated" not in name_lower
        contains_protein = "protein" in name_lower
        contains_hydrolysed = "hydrolysed" in name_lower
        contains_reconstituted = "reconstituted" in name_lower

        final_name = self.get_final_name(name_lower)

        if contains_pea_soy_faba and (contains_hydrated or contains_reconstituted) and contains_protein:
            self.ingredients = [
                Ingredient("water", [], 0.0, self.name, ordered = False),
                Ingredient(final_name + " concentrate", [], 0.0, self.name, ordered = False),
                Ingredient(final_name + " isolate", [], 0.0, self.name, ordered = False),
            ]
        elif "soy" in name_lower and contains_protein and contains_hydrolysed:
            self.ingredients = [
                Ingredient(final_name + " concentrate", [], 0.0, self.name, ordered = False),
                Ingredient(final_name + " isolate", [], 0.0, self.name, ordered = False),
            ]
        elif contains_pea_soy_faba and contains_protein:
            self.ingredients = [
                Ingredient(final_name + " concentrate", [], 0.0, self.name, ordered = False),
                Ingredient(final_name + " isolate", [], 0.0, self.name, ordered = False),
            ]
        else:
            self.ingredients = [
                Ingredient("water", [], 0.0, self.name, ordered = False),
                Ingredient(final_name, [], 0.0, self.name, ordered = False),
            ]

        self.ordered = False

    @staticmethod
    def get_final_name(self, name: str) -> str:
        """
        Extract the final name for the ingredient.
        """
        hydrated = "hydrated "
        reconstituted = "reconstituted "
        textured = "textured "
        cooked = "cooked "

        name_prov = name.split(cooked)[-1] if cooked in name else name
        name_prov = name.split(hydrated)[-1] if hydrated in name_prov else name_prov
        name_prov = name_prov.split(reconstituted)[-1] if reconstituted in name_prov else name_prov
        name_final = name_prov.split(textured)[-1] if textured in name_prov else name_prov

        return name_final

    def get_base_level_ingredients(self, path: list, product_id: str, ing_name: str, counts: dict, unclear_cases: list) -> None:
        """
        Recursively collect base-level ingredients and track unclear cases.
        """
        if not self.ingredients:
            counts[self.name] += 1
            if self.name == ing_name:
                unclear_cases.append(path + [self.name, product_id])
        else:
            for sub_ingredient in self.ingredients:
                sub_ingredient.get_base_level_ingredients(path + [self.name], product_id, ing_name, counts, unclear_cases)

    def check_percentages(self, product_id: str, problematic_percentages_set: set) -> None:
        """
        Recursively check for problematic percentage values.
        """
        if self.amounts == 0.0:
            if self.ingredients:
                for sub_ingredient in self.ingredients:
                    if sub_ingredient.amounts != 0.0:
                        problematic_percentages_set.add(product_id)
                    sub_ingredient.check_percentages(product_id, problematic_percentages_set)

    def percentage_to_decimal(self) -> None:
        """
        Recursively convert percentage values to decimals for all ingredients.
        Returns True if all amounts are specified, False otherwise.
        """
        all_amounts_specified = True
        for sub_ingredient in self.ingredients:
            sub_ingredient.amounts = self.amounts * sub_ingredient.amounts / 100
            if sub_ingredient.amounts == 0.0:
                all_amounts_specified = False
            sub_ingredient.percentage_to_decimal()
            sub_ingredient.amounts = round(sub_ingredient.amounts / 100,6)
        if all_amounts_specified and self.ingredients:
            self.ingredients[0].amounts = 0.0 #to avoid that optimization algorithm is overdetermined

    def print_ingredient_structure(self) -> None:
        """
        Recursively print the ingredient structure.
        """
        print(self.amounts)
        print(self.name)
        if self.ingredients:
            for sub_ingredient in self.ingredients:
                sub_ingredient.print_ingredient_structure()
    
    def find_missing_nutritional_data(self,nutritional_data,reference_nutritional_data,missing_nutritional_data) -> None:
        """
        Recursively find missing nutritional data for ingredients.
        """
        if self.name not in list(nutritional_data["Ingredient"]) and self.name not in list(reference_nutritional_data["Ingredient"]) and not self.ingredients:
            missing_nutritional_data.add(self.name)
        if self.ingredients:
            for sub_ingredient in self.ingredients:
                sub_ingredient.find_missing_nutritional_data(nutritional_data, reference_nutritional_data, missing_nutritional_data)

    def count_composing_ingredients(self, counter) -> int:
        """
        Recursively count the number of ingredients that compose this ingredient.
        """
        for ingredient in self.ingredients:
            if not ingredient.ingredients:
                counter += 1
            else:
                counter = ingredient.count_composing_ingredients(counter)
        return counter
    
    def define_optimization_parameters(self, optimization, parent, depth: int = 1, counters: dict = None, rehydrated_protein_ingredients_list: list = None, total_initial_guess: float = 1.0) -> None:
        """
        Recursively define optimization parameters for each ingredient.
        """
        counters[depth] = counters.get(depth, 0) + 1
        #print(f'{self.name}: depth = {depth} and counter = {counters[depth]}')

        n_ingredients = len(parent.ingredients)
        initial_guess_first_ingredient = total_initial_guess * 0.5 / (1 - 0.5**(n_ingredients))
        initial_guess_ingredient = initial_guess_first_ingredient * (0.5 ** (counters[depth] - 1))

        if not self.ingredients:
            optimization.objective_names.append(self.name)
            optimization.set_bounds(self.name)
            optimization.collect_nutritional_data(self)
            if self.amounts != float(0.0):
                optimization.add_fixed_amounts_constraint(self,lower_index=len(optimization.bounds)-1,upper_index=len(optimization.bounds)-1) # -1 for lower index because counter starts at 1 instead of 0
                optimization.initial_guess.append(self.amounts)
            else:
                if self.name in list(optimization.food_additive_dosage['name']):
                    max_dosage_lookup = dict(zip(optimization.food_additive_dosage['name'], optimization.food_additive_dosage['max_dosage_percent']))
                    geo_mean_dosage = max_dosage_lookup[self.name.lower()] * 0.01 / 10
                    optimization.initial_guess.append(geo_mean_dosage)
                else:
                    optimization.initial_guess.append(initial_guess_ingredient)
            optimization.add_inequality_constraint(counters,depth,len(optimization.bounds),self,parent,rehydrated_protein_ingredients_list) 

        else:
            if self.amounts != float(0.0):
                optimization.add_fixed_amounts_constraint(self,lower_index=len(optimization.bounds),upper_index=len(optimization.bounds)-1) # NOT -1 for lower index because counter has not been incremented since this ingredient has sub-ingredients
            optimization.add_inequality_constraint(counters,depth,len(optimization.bounds),self,parent,rehydrated_protein_ingredients_list)

            for sub_ingredient in self.ingredients:
                sub_ingredient.define_optimization_parameters(optimization,self,depth+1,counters,rehydrated_protein_ingredients_list,initial_guess_ingredient)