import pandas as pd
from Models.Product import Product
from scipy.optimize import minimize
import numpy as np
from math import isnan
from typing import Tuple, List, Dict
import warnings
class Optimization:

    def __init__(self,method: str = "SLSQP", options: dict ={"disp": True}):
        """
        Initializes the Optimization class.
        """

        self.method = method
        self.options = options
        self.objective_names = []
        self.constraints = []
        self.constraints_strings = []
        self.bounds = []
        self.initial_guess = []
        self.carbs = []
        self.fat = []
        self.protein = []
        self.fiber = []
        self.sugar = []
        self.saturated_fat = []
        self.salt = []
        self.food_additive_dosage = pd.read_csv("Data/ingredient_estimation/food_additive_dosage.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.nutritional_data = pd.read_csv("Data/ingredient_estimation/nutritional_values_ingredients.csv", sep=None, engine="python", encoding="utf-8-sig")
        self.reference_nutritional_data = pd.read_csv("Data/ingredient_estimation/product_link_ingredient_estimation.csv", sep=None, engine="python", encoding="utf-8-sig")
    
    def add_total_amount_constraints(self, product):
        """
        Adds a constraint to the optimization problem to ensure that the total amount of ingredients sums up to 100% (or 1 in fraction).
        Products from the brand "bio cereal" are allowed to have a total amount of ingredients between 100% and 125% (1 and 1.25 in fraction) to account for water absorption during cooking, due to different reporting.
        """
        n_ingredients = 0
        for ingredient in product.ingredients:
            if ingredient.ingredients:
                n_ingredients = ingredient.count_composing_ingredients(n_ingredients)
            else:
                n_ingredients += 1
        if product.brand != "bio Cereal":
            self.constraints.append({"type": "eq", "fun": self.create_eq_constraint(0,n_ingredients-1,1)})
            self.constraints_strings.append(self.create_equation_string_eq(0,n_ingredients-1,1))
        else:
            self.constraints.append({"type": "ineq", "fun": self.create_ineq_constraint_larger_than_fixed_value(0,n_ingredients-1,1)})
            self.constraints.append({"type": "ineq", "fun": self.create_ineq_constraint_smaller_than_fixed_value(0,n_ingredients-1,1.25)})
            self.constraints_strings.append(self.create_equation_string_eq(0,n_ingredients-1,1))

    def set_bounds(self,ingredient_name):
        """
        Sets the bounds for the optimization variables based on the ingredient name.
        If the ingredient is a protein concentrate or isolate, the lower bound is set to 0 to allow for cases where only isolates or concentrates are used rather than a mixture.
        If the ingredient is a food additive with known dosage limits, the bounds are set according to those limits.
        Otherwise, the bounds are set to a default range of 0.0001 to 1.
        """

        max_dosage_lookup = dict(zip(self.food_additive_dosage['name'], self.food_additive_dosage['max_dosage_percent']))
        min_dosage_lookup = dict(zip(self.food_additive_dosage['name'], self.food_additive_dosage['min_dosage_percent']))

        if "protein concentrate" in ingredient_name.lower() or "protein isolate" in ingredient_name.lower():
            self.bounds.append((0,1))   #set lower bound to zero, because it is possible that only the isolate or concentrate are used for a product.
        elif ingredient_name.lower() in max_dosage_lookup:
            self.bounds.append((min_dosage_lookup[ingredient_name.lower()] * 0.01, max_dosage_lookup[ingredient_name.lower()] * 0.01)) # Convert percentage to fraction (0.01)
        else:
            self.bounds.append((0.0001,1))

    def collect_nutritional_data(self,ingredient):
        """
        Collects the nutritional data for the given ingredient or a close proxy from the csv input file. 
        Appends the nutritional data to the respective lists for carbohydrates, fat, protein, fiber, sugar, saturated fat, and salt.
        If no data is available for the ingredient, it appends 0.0 for all nutritional values. In this case the ingredient quantity is estimated based on constraints but without contributing to the optimization.
        This is mainly the case for additives.
        """

        if ingredient.name in list(self.nutritional_data["Ingredient"]):
            index = list(self.nutritional_data["Ingredient"]).index(ingredient.name)
            self.carbs.append(list(self.nutritional_data["Carbohydrates_g"])[index])
            self.fat.append(list(self.nutritional_data["Total_fat_g"])[index])
            self.protein.append(list(self.nutritional_data["Protein_g"])[index])
            self.fiber.append(list(self.nutritional_data["Fiber_g"])[index])
            self.sugar.append(list(self.nutritional_data["Sugar_g"])[index])
            self.saturated_fat.append(list(self.nutritional_data["Saturated_fat_g"])[index])
            self.salt.append(round(list(self.nutritional_data["Sodium_mg"])[index]/1000/0.3937,6))
        elif ingredient.name in list(self.reference_nutritional_data["Ingredient"]):
            name = self.reference_nutritional_data.loc[self.reference_nutritional_data['Ingredient'] == ingredient.name]["Product group"].iloc[0]
            index = list(self.nutritional_data["Ingredient"]).index(name)
            self.carbs.append(list(self.nutritional_data["Carbohydrates_g"])[index])
            self.fat.append(list(self.nutritional_data["Total_fat_g"])[index])
            self.protein.append(list(self.nutritional_data["Protein_g"])[index])
            self.fiber.append(list(self.nutritional_data["Fiber_g"])[index])
            self.sugar.append(list(self.nutritional_data["Sugar_g"])[index])
            self.saturated_fat.append(list(self.nutritional_data["Saturated_fat_g"])[index])
            self.salt.append(round(list(self.nutritional_data["Sodium_mg"])[index]/1000/0.3937,6))
        else:
            self.carbs.append(0.0)
            self.fat.append(0.0)
            self.protein.append(0.0)
            self.fiber.append(0.0)
            self.sugar.append(0.0)
            self.saturated_fat.append(0.0)
            self.salt.append(0.0)

    def add_fixed_amounts_constraint(self,ingredient,lower_index,upper_index):
        """
        Adds an equality constraint to the optimization problem for ingredients with fixed amounts.
        This ensures that the amount of the ingredient is equal to the specified value on the ingredient list.
        """

        n_composing_ingredients = ingredient.count_composing_ingredients(counter = 0)
        self.constraints.append({"type": "eq", "fun": self.create_eq_constraint(lower_index,upper_index+n_composing_ingredients,ingredient.amounts)})
        self.constraints_strings.append(self.create_equation_string_eq(lower_index,upper_index+n_composing_ingredients,ingredient.amounts))
    
    def add_inequality_constraint(self,counters,depth,position_objective_function,ingredient,ingredient_parent,rehydrated_protein_ingredients_list) -> dict:
        """
        Adds inequality constraints to the optimization problem to ensure that the order of the ingredient list (above 2% weight) is reflecting the dosage amounts.
        Since cooked or rehydrated ingredients have been separated into dry ingredients and water, constraints are added for these ingredients to ensure reasonable rehydration levels.
        Finally, it adds inequality constraints to ensure that groups of additives maintain total dosage levels.
        """

        ingredient_index = counters[depth] - 1 # -1 because counter starts at 1 instead of 0
        if ingredient.amounts == 0.0 and ingredient.name in list(self.food_additive_dosage['name']) and "thyme oil" not in ingredient.name and ingredient.ingredients:
            max_dosage_lookup = dict(zip(self.food_additive_dosage['name'], self.food_additive_dosage['max_dosage_percent']))
            n_composing_ingredients = ingredient.count_composing_ingredients(counter = 0)
            #print(n_composing_ingredients)
            equation_string = self.create_equation_string_max_dosage_group(max_dosage_lookup[ingredient.name.lower()] * 0.01,position_objective_function,position_objective_function+n_composing_ingredients-1)
            equation = self.creat_ineq_constraint_max_dosage_group(max_dosage_lookup[ingredient.name.lower()] * 0.01,position_objective_function,position_objective_function+n_composing_ingredients-1)
            self.constraints.append({"type": "ineq", "fun": equation})
            self.constraints_strings.append(equation_string)
        elif ingredient_index > 0:
            previous_ingredient = ingredient_parent.ingredients[ingredient_index-1]
            if (previous_ingredient.amounts == 0.0 or ingredient.amounts == 0.0) and (isinstance(ingredient_parent, Product) or ingredient_parent.ordered):
                n_composing_ingredients = ingredient.count_composing_ingredients(counter = 0)
                n_composing_ingredients_previous = previous_ingredient.count_composing_ingredients(counter = 0)
                if n_composing_ingredients_previous == 0 and n_composing_ingredients == 0:
                    equation_string = self.create_equation_string_ineq(position_objective_function-2,position_objective_function-2,position_objective_function-1,position_objective_function-1)
                    equation = self.create_ineq_constraint(position_objective_function-2,position_objective_function-2,position_objective_function-1,position_objective_function-1)
                elif n_composing_ingredients_previous == 0 and n_composing_ingredients > 0:
                    equation_string = self.create_equation_string_ineq(position_objective_function-1,position_objective_function-1,position_objective_function,position_objective_function+n_composing_ingredients-1)
                    equation = self.create_ineq_constraint(position_objective_function-1,position_objective_function-1,position_objective_function,position_objective_function+n_composing_ingredients-1)
                elif n_composing_ingredients_previous > 0 and n_composing_ingredients == 0:
                    equation_string = self.create_equation_string_ineq(position_objective_function-n_composing_ingredients_previous-1,position_objective_function-2,position_objective_function-1,position_objective_function-1)
                    equation = self.create_ineq_constraint(position_objective_function-n_composing_ingredients_previous-1,position_objective_function-2,position_objective_function-1,position_objective_function-1)
                elif n_composing_ingredients_previous > 0 and n_composing_ingredients > 0:
                    equation_string = self.create_equation_string_ineq(position_objective_function- n_composing_ingredients_previous,position_objective_function-1,position_objective_function,position_objective_function+n_composing_ingredients-1)
                    equation = self.create_ineq_constraint(position_objective_function- n_composing_ingredients_previous,position_objective_function-1,position_objective_function,position_objective_function+n_composing_ingredients-1)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
        elif ingredient_index == 0 and not isinstance(ingredient_parent, Product) and not ingredient_parent.ordered and ingredient_parent.name in rehydrated_protein_ingredients_list: # and not ingredient_parent.ordered
            if "hydrated" in ingredient_parent.name.lower() and "protein" in ingredient_parent.name.lower() and "dehydrated" not in ingredient_parent.name.lower() and "egg" not in ingredient_parent.name.lower() or "reconstituted" in ingredient_parent.name.lower():
                equation_string = self.create_equation_string_hydrated_protein_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_hydrated_protein_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
                equation_string = self.create_equation_string_hydrated_protein_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_hydrated_protein_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
            elif "rehydrated egg powder" in ingredient_parent.name.lower():
                equation_string = self.create_equation_string_hydrated_egg_powder_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_hydrated_egg_powder_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
                equation_string = self.create_equation_string_hydrated_egg_powder_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_hydrated_egg_powder_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
            elif "rehydrated egg white powder" in ingredient_parent.name.lower():
                equation_string = self.create_equation_string_hydrated_egg_white_powder_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_hydrated_egg_white_powder_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
                equation_string = self.create_equation_string_hydrated_egg_white_powder_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_hydrated_egg_white_powder_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
            elif "rehydrated egg yolk powder" in ingredient_parent.name.lower():
                equation_string = self.create_equation_string_hydrated_egg_yolk_powder_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_hydrated_egg_yolk_powder_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
                equation_string = self.create_equation_string_hydrated_egg_yolk_powder_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_hydrated_egg_yolk_powder_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
            elif "cooked" in ingredient_parent.name.lower():
                equation_string = self.create_equation_string_cooked_grains_and_pulses_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_cooked_grains_and_pulses_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
                equation_string = self.create_equation_string_cooked_grains_and_pulses_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_cooked_grains_and_pulses_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
            elif "rehydrated" in ingredient_parent.name.lower() and "juice concentrate" in ingredient_parent.name.lower():
                equation_string = self.create_equation_string_rehydrated_juice_concentrate_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_rehydrated_juice_concentrate_min(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)
                equation_string = self.create_equation_string_rehydrated_juice_concentrate_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                equation = self.creat_ineq_constraint_rehydrated_juice_concentrate_max(position_objective_function-1, position_objective_function, position_objective_function + len(ingredient_parent.ingredients) - 2)
                self.constraints.append({"type": "ineq", "fun": equation})
                self.constraints_strings.append(equation_string)

        self.set_counters_above_depth_to_zero(counters,depth)
        return counters

    def run(self,product,results_overview,results_total_estimated,results_total_label,res_tot_estimated_no_tofu_tempeh,res_tot_label_no_tofu_tempeh,total_weight_ingredients) -> Tuple[List, List, List, List, List, Dict]:
        """
        Runs the optimization for a given product, stores the results in the product object, and updates the results overview and total estimated and label values.
        """

        #objective_function, weights = self.define_objective_function(product)
        objective_function, gradient, weights = self.define_objective_function(product)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Values in x were outside bounds", category=RuntimeWarning)
            result = minimize(objective_function, self.initial_guess, jac=gradient, method=self.method, bounds=self.bounds, constraints=self.constraints,options=self.options)
        print(product.id)

        absolute_error_nutrients, relative_error_nutrients = self.calculate_model_error_per_nutrient(result.x, product, weights.keys())

        abs_value_estimated = sum(np.array(result.x)*np.nansum(np.array([self.carbs,self.fat,self.protein,self.fiber,self.sugar,self.saturated_fat,self.salt]), axis = 0))
        abs_value_label = np.nansum([product.carbs,product.fat,product.protein,product.fiber,product.sugar,product.saturated_fat,product.salt])

        results_overview.append([
            product.id,
            product.product_details,
            result.fun,
            abs_value_estimated,
            abs_value_label,
            abs(abs_value_estimated - abs_value_label),
            abs(abs_value_estimated - abs_value_label) / abs_value_label*100,
            absolute_error_nutrients["carbs"],
            relative_error_nutrients["carbs"],
            absolute_error_nutrients["fat"],
            relative_error_nutrients["fat"],
            absolute_error_nutrients["protein"],
            relative_error_nutrients["protein"],
            absolute_error_nutrients["fiber"],
            relative_error_nutrients["fiber"],
            absolute_error_nutrients["sugar"],
            relative_error_nutrients["sugar"],
            absolute_error_nutrients["saturated_fat"],
            relative_error_nutrients["saturated_fat"],
            absolute_error_nutrients["salt"],
            relative_error_nutrients["salt"],
            result.message
        ])

        if result.message == "Optimization terminated successfully":
            product.optimization_success = True
            total_weight_ingredients[product.id] = sum(result.x)
            result_merged = self.merge_results(result.x)
            product.ingredients_quantified = result_merged

            results_total_estimated.append(abs_value_estimated)
            results_total_label.append(abs_value_label)
            if product.product_details != "tofu" and product.product_details != "tempeh":
                res_tot_estimated_no_tofu_tempeh.append(abs_value_estimated)
                res_tot_label_no_tofu_tempeh.append(abs_value_label)

        return results_overview, results_total_estimated, results_total_label, res_tot_estimated_no_tofu_tempeh, res_tot_label_no_tofu_tempeh, total_weight_ingredients

    def define_objective_function(self, product):
        names = ["carbs", "fat", "protein", "fiber", "sugar", "saturated_fat", "salt"]
        A = np.array([getattr(self, n) for n in names], dtype=float)      # 7 x n_ingredients
        b = np.array([float(getattr(product, n)) for n in names])
        mask = ~np.isnan(b)
        A, b = A[mask], b[mask]
        tol = np.array([self.eu_tolerance(n, v) for n, v in zip(np.array(names)[mask], b)])
        W = 1.0 / tol**2

        def f(x):
            r = A @ x - b
            return float(np.sum(W * r**2))

        def grad(x):
            r = A @ x - b
            return 2.0 * A.T @ (W * r)

        return f, grad, {n: 1 for n in names}   # keeps calculate_model_error_per_nutrient working

    @staticmethod
    def eu_tolerance(nutrient, value):
        v = abs(value)
        if nutrient in ("carbs", "protein", "fiber", "sugar"):
            return 2.0 if v < 10 else (0.2 * v if v <= 40 else 8.0)
        if nutrient == "fat":
            return 1.5 if v < 10 else (0.2 * v if v <= 40 else 8.0)
        if nutrient == "saturated_fat":
            return 2 if v < 4 else 0.2 * v
        if nutrient == "salt":
            return 0.375 if v < 1.25 else 0.2 * v

    """ def define_objective_function(self,product) -> Tuple[callable, dict]:
        ""
        Defines the objective function for the optimization problem as:

        sum(weight_nutrient * (sum(x_i * nutritional_value_ingredient_i) - nutritional_value_product_nutrient)^2)
         
        Change the weights to give more relevance to specific nutrients.
        ""


        weights = {
            "carbs": 1,
            "fat": 1,
            "protein": 1,
            "fiber": 1,
            "sugar": 1,
            "saturated_fat": 1,
            "salt": 1
        }

        nutrition_objectives = self.create_nutrition_objectives(product, weights.keys())
        
        nutrients = {
            name: (weights[name], nutrition_objectives[name], getattr(product, name))
            for name in weights
        }

        def objective_function_nutrition(x):
            objective_function = 0
            for name, (weight, func, value) in nutrients.items():
                if not isnan(value):
                    objective_function += weight * func(x)
            return objective_function

        return objective_function_nutrition, weights

    def create_nutrition_objectives(self,product,nutrients) -> dict:
        ""
        Creates a dictionary of objective functions for each nutrient, where each function calculates the squared difference
        between the estimated nutritional value from the ingredients and the actual nutritional value of the product for that nutrient.
        ""
        
        objectives = {}
        for nutrient in nutrients:
            nutritional_value_ingredients = getattr(self, nutrient)
            nutritional_value_product = getattr(product, nutrient)        

            def objective_func(x, ingr_vals=nutritional_value_ingredients, prod_val=nutritional_value_product):
            
                return (sum(np.array(x)*np.array(ingr_vals)) - float(prod_val))**2
            
            objectives[nutrient] = objective_func
        
        return objectives """

    def calculate_model_error_per_nutrient(self, estimated_ingredients, product, nutrients) -> Tuple[Dict, Dict]:
        """
        Calculates the absolute and relative error of the model for each nutrient by comparing the estimated nutritional value from the
        ingredients with the actual nutritional value of the product for that nutrient.

        Returns two dictionaries: one for absolute error and one for relative error, with nutrient names as keys and error values as values.
        """

        abs_error = {}
        rel_error = {}

        for nutrient in nutrients:
            estimated_value = sum(np.array(estimated_ingredients) * np.array(getattr(self, nutrient)))
            product_value = float(getattr(product, nutrient))
            abs_error[nutrient] = estimated_value - product_value
            rel_error[nutrient] = (estimated_value - product_value) / product_value * 100 if product_value != 0.0 else float("NaN")

        return abs_error, rel_error

    def merge_results(self, values) -> List[Tuple[str, float]]:
        """
        Merges the optimization results with the corresponding ingredient names to create a list of tuples containing ingredient names and their estimated amounts in the product formulation.
        """

        if len(self.objective_names) != len(values):
            raise ValueError("Both lists must be of the same length.")
        
        merged = {}
        for name, value in zip(self.objective_names, values):
            if name in merged:
                merged[name] += value
            else:
                merged[name] = value

        result = list(merged.items())
        return result

    @staticmethod
    def set_counters_above_depth_to_zero(counters, current_depth) -> dict:
        """
        Sets the counters for all depths above the current depth to zero.
        This is used to ensure that the correct indices are used for the optimization variables when adding constraints for ingredients at different levels of the ingredient hierarchy.
        """

        for depth in list(counters.keys()):
            if depth > current_depth:
                counters[depth] = 0
        return counters

    @staticmethod
    def create_eq_constraint(lower_index,upper_index,value) -> callable:
        """
        Creates an equality constraint function that ensures the sum of the optimization variables from lower_index to upper_index is equal to a specified value.
        Used to enforce that the total amount of ingredients sums up to 100% (or 1 in fraction) and to set fixed amounts for specific ingredients and ingredient groups based on the ingredient list.
        """

        def constraint_func(x):
            return sum(x[lower_index:upper_index+1]) - value
        return constraint_func
    
    @staticmethod
    def create_ineq_constraint_larger_than_fixed_value(lower_index,upper_index,value) -> callable:
        """
        Creates an inequality constraint function that ensures the sum of the optimization variables from lower_index to upper_index is larger than a specified value.
        Used to enforce that the total amount of ingredients is larger than 100% (or 1 in fraction) to account for water absorption during cooking, due to different reporting in certain products.
        """

        def constraint_func(x):
            return sum(x[lower_index:upper_index+1]) - value
        return constraint_func
    
    @staticmethod
    def create_ineq_constraint_smaller_than_fixed_value(lower_index,upper_index,value) -> callable:
        """
        Creates an inequality constraint function that ensures the sum of the optimization variables from lower_index to upper_index is smaller than a specified value.
        Used to enforce that the total amount of ingredients is smaller than 125% (or 1.25 in fraction) to account for water absorption during cooking, due to different reporting in certain products.
        """

        def constraint_func(x):
            return value - sum(x[lower_index:upper_index+1])
        return constraint_func
    
    @staticmethod
    def create_equation_string_eq(lower_index,upper_index,value) -> str:
        """
        Creates a string representation of the equality constraint for better interpretability and debugging.
        """

        equation = "-" + str(value)
        for i in range(lower_index,upper_index+1):
            equation = equation + " + x[" + str(i) + "]"
        return equation

    @staticmethod
    def create_ineq_constraint(lower_index_1, upper_index_1, lower_index_2, upper_index_2,
                        threshold: float = 0.015, sharpness: float = 175, relaxation: float = 0.0075) -> callable:
        """
        Creates a smooth inequality constraint function that enforces a specific order between two groups of ingredients based on their indices in the optimization variable array.
        The constraint ensures that the sum of the first group of ingredients (from lower_index_1 to upper_index_1) is greater than the sum of the second group of ingredients (from lower_index_2 to upper_index_2) when the total dosage of these groups exceeds a certain threshold.
        The sharpness parameter controls how quickly the constraint transitions from inactive to active as the total dosage crosses the threshold, while the relaxation parameter allows for a small margin of error when the constraint is active.
        This was necessary for the optimization algorithm to converge, as a swift transition from inactive to active constraint caused convergence issues.
        Currently the parameters are set so that ordering is deactivated between ingredient shares of 1.5% - 2.25%. The legal threshold in EU legislation is 2%.
        """

        def constraint_func(x):
            s1 = np.sum(x[lower_index_1:upper_index_1+1])
            s2 = np.sum(x[lower_index_2:upper_index_2+1])
            
            t = max(s1, s2)
            gate = 1 / (1 + np.exp(-sharpness*(t - threshold)))  # 0 → inactive, 1 → active
            
            return gate * (s1 - s2) + (1 - gate) * relaxation  # smooth transition
        
        return constraint_func
    
    @staticmethod
    def creat_ineq_constraint_max_dosage_group(dosage_limit,lower_index,upper_index) -> callable:
        """
        Creates an inequality constraint function that ensures the sum of the optimization variables from lower_index to upper_index does not exceed a specified dosage limit.
        This was implemented for ingredients reported in groups on ingredient lists and typically not exceed a total dosage limit, such as plant concentrates or spices.
        """
        
        def constraint_func(x):
            return dosage_limit - sum(x[lower_index:upper_index+1])
        return constraint_func
    
    @staticmethod
    def create_equation_string_max_dosage_group(dosage_limit,lower_index,upper_index) -> str:
        """
        Creates a string representation of the max dosage inequality constraint for better interpretability and debugging.
        """

        equation = str(dosage_limit)
        for i in range(lower_index,upper_index+1):
            equation = equation + " - x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def creat_ineq_constraint_hydrated_protein_min(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration of protein ingredients is at least 1.5 times the amount of the protein ingredients,
        based on typical rehydration levels for proteins.
        """
        
        def constraint_func(x):
            return x[index_1] - 1.5 * sum(x[lower_index_2:upper_index_2+1])
        return constraint_func
    
    @staticmethod
    def creat_ineq_constraint_hydrated_protein_max(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration of protein ingredients does not exceed 3 times the amount of the protein ingredients,
        based on typical rehydration levels for proteins.
        """
        
        def constraint_func(x):
            return 3 * sum(x[lower_index_2:upper_index_2+1]) - x[index_1]
        return constraint_func

    @staticmethod
    def create_equation_string_hydrated_protein_min(index_1,lower_index_2,upper_index_2) -> str:
        """
        Creates a string representation of the min protein rehydration inequality constraint for better interpretability and debugging.
        """

        equation = "x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " - 1.5 * x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def create_equation_string_hydrated_protein_max(index_1,lower_index_2,upper_index_2):
        """
        Creates a string representation of the max protein rehydration inequality constraint for better interpretability and debugging.
        """

        equation = "-x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " + 3 * x[" + str(i) + "]"
        return equation

    @staticmethod
    def creat_ineq_constraint_cooked_grains_and_pulses_min(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration / cooking of grains and pulses is at least 1.3 times the amount of the ingredients,
        based on typical rehydration levels for grains and pulses.
        """
        
        def constraint_func(x):
            return x[index_1] - 1.3 * sum(x[lower_index_2:upper_index_2+1])
        return constraint_func
    
    @staticmethod
    def creat_ineq_constraint_cooked_grains_and_pulses_max(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration / cooking of grains and pulses does not exceed 2.8 times the amount of the ingredients,
        based on typical rehydration levels for grains and pulses.
        """
        
        def constraint_func(x):
            return 2.8 * sum(x[lower_index_2:upper_index_2+1]) - x[index_1]
        return constraint_func
    
    @staticmethod
    def creat_ineq_constraint_rehydrated_juice_concentrate_min(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration / cooking of grains and pulses is at least 1.3 times the amount of the ingredients,
        based on typical rehydration levels for grains and pulses.
        """
        
        def constraint_func(x):
            return x[index_1] - 5 * sum(x[lower_index_2:upper_index_2+1])
        return constraint_func
    
    @staticmethod
    def creat_ineq_constraint_rehydrated_juice_concentrate_max(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration / cooking of grains and pulses does not exceed 2.8 times the amount of the ingredients,
        based on typical rehydration levels for grains and pulses.
        """
        
        def constraint_func(x):
            return 6 * sum(x[lower_index_2:upper_index_2+1]) - x[index_1]
        return constraint_func

    @staticmethod
    def create_equation_string_cooked_grains_and_pulses_min(index_1,lower_index_2,upper_index_2) -> str:
        """
        Creates a string representation of the min grains / pulses rehydration inequality constraint for better interpretability and debugging.
        """
        
        equation = "x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " - 1.3 * x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def create_equation_string_cooked_grains_and_pulses_max(index_1,lower_index_2,upper_index_2):
        """
        Creates a string representation of the max grains / pulses rehydration inequality constraint for better interpretability and debugging.
        """
        
        equation = "-x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " + 2.8 * x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def create_equation_string_rehydrated_juice_concentrate_min(index_1,lower_index_2,upper_index_2) -> str:
        """
        Creates a string representation of the min grains / pulses rehydration inequality constraint for better interpretability and debugging.
        """
        
        equation = "x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " - 5 * x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def create_equation_string_rehydrated_juice_concentrate_max(index_1,lower_index_2,upper_index_2):
        """
        Creates a string representation of the max grains / pulses rehydration inequality constraint for better interpretability and debugging.
        """
        
        equation = "-x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " + 6 * x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def creat_ineq_constraint_hydrated_egg_powder_min(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration of egg powder ingredients is at least 2.8 times the amount of the egg powder ingredients,
        based on typical rehydration levels for egg powder.
        """
        
        def constraint_func(x):
            return x[index_1] - 2.8 * sum(x[lower_index_2:upper_index_2+1])
        return constraint_func
    
    @staticmethod
    def creat_ineq_constraint_hydrated_egg_powder_max(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration of egg powder ingredients does not exceed 3.2 times the amount of the egg powder ingredients,
        based on typical rehydration levels for egg powder.
        """
        
        def constraint_func(x):
            return 3.2 * sum(x[lower_index_2:upper_index_2+1]) - x[index_1]
        return constraint_func

    @staticmethod
    def create_equation_string_hydrated_egg_powder_min(index_1,lower_index_2,upper_index_2) -> str:
        """
        Creates a string representation of the min egg powder rehydration inequality constraint for better interpretability and debugging."""
        
        equation = "x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " - 2.8 * x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def create_equation_string_hydrated_egg_powder_max(index_1,lower_index_2,upper_index_2) -> str:
        """
        Creates a string representation of the max egg powder rehydration inequality constraint for better interpretability and debugging.
        """
        
        equation = "-x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " + 3.2 * x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def creat_ineq_constraint_hydrated_egg_white_powder_min(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration of egg white powder ingredients is at least 7.15 times the amount of the egg white powder ingredients,
        based on typical rehydration levels for egg white powder.
        """
        
        def constraint_func(x):
            return x[index_1] - 7.15 * sum(x[lower_index_2:upper_index_2+1])
        return constraint_func
    
    @staticmethod
    def creat_ineq_constraint_hydrated_egg_white_powder_max(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration of egg white powder ingredients does not exceed 7.5 times the amount of the egg white powder ingredients,
        based on typical rehydration levels for egg white powder.
        """
        
        def constraint_func(x):
            return 7.5 * sum(x[lower_index_2:upper_index_2+1]) - x[index_1]
        return constraint_func

    @staticmethod
    def create_equation_string_hydrated_egg_white_powder_min(index_1,lower_index_2,upper_index_2) -> str:
        """
        Creates a string representation of the min egg white powder rehydration inequality constraint for better interpretability and debugging.
        """
        
        equation = "x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " - 7.15 * x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def create_equation_string_hydrated_egg_white_powder_max(index_1,lower_index_2,upper_index_2) -> str:
        """
        Creates a string representation of the max egg white powder rehydration inequality constraint for better interpretability and debugging.
        """
        
        equation = "-x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " + 7.5 * x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def creat_ineq_constraint_hydrated_egg_yolk_powder_min(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration of egg yolk powder ingredients is at least 1.15 times the amount of the egg yolk powder ingredients,
        based on typical rehydration levels for egg yolk powder.
        """
        
        def constraint_func(x):
            return x[index_1] - 1.15 * sum(x[lower_index_2:upper_index_2+1])
        return constraint_func
    
    @staticmethod
    def creat_ineq_constraint_hydrated_egg_yolk_powder_max(index_1,lower_index_2,upper_index_2) -> callable:
        """
        Creates an inequality constraint function that ensures the amount of water added for rehydration of egg yolk powder ingredients does not exceed 1.3 times the amount of the egg yolk powder ingredients,
        based on typical rehydration levels for egg yolk powder.
        """
        
        def constraint_func(x):
            return 1.3 * sum(x[lower_index_2:upper_index_2+1]) - x[index_1]
        return constraint_func

    @staticmethod
    def create_equation_string_hydrated_egg_yolk_powder_min(index_1,lower_index_2,upper_index_2) -> str:
        """
        Creates a string representation of the min egg yolk powder rehydration inequality constraint for better interpretability and debugging.
        """
        
        equation = "x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " - 1.15 * x[" + str(i) + "]"
        return equation
    
    @staticmethod
    def create_equation_string_hydrated_egg_yolk_powder_max(index_1,lower_index_2,upper_index_2) -> str:
        """
        Creates a string representation of the max egg yolk powder rehydration inequality constraint for better interpretability and debugging.
        """
        
        equation = "-x[" + str(index_1) + "]"
        for i in range(lower_index_2,upper_index_2+1):
            equation = equation + " + 1.3 * x[" + str(i) + "]"
        return equation

    @staticmethod
    def create_equation_string_ineq(lower_index_1,upper_index_1,lower_index_2,upper_index_2) -> str:
        """
        Creates a string representation of the inequality constraint for better interpretability and debugging.
        """

        if lower_index_1 == upper_index_1:
            equation = "x[" + str(lower_index_1) + "]"
            for i in range(lower_index_2,upper_index_2+1):
                equation = equation + " - x[" + str(i) + "]"
        elif lower_index_2 == upper_index_2:
            equation = "-x[" + str(lower_index_2) + "]"
            for i in range(lower_index_1,upper_index_1+1):
                equation = equation + " + x[" + str(i) + "]"
        else:
            equation = "x[" + str(lower_index_1) + "]"
            for i in range(lower_index_1+1,upper_index_1+1):
                equation = equation + " + x[" + str(i) + "]"
            for j in range(lower_index_2,upper_index_2+1):
                equation = equation + " - x[" + str(j) + "]"
        return equation
    

