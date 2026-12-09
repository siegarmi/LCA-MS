import re
import pandas as pd
from typing import Any, List, Optional, Tuple
class Product:
    """
    Represents a product with various attributes parsed from a DataFrame row.
    """
    semicolon = re.compile(r";\s*")
    comma = re.compile(r",\s*")
    underscore = re.compile(r"_\s*")
    round_bracket_open = re.compile(r"\(")
    square_bracket_open = re.compile(r"\[")
    percentage_values = re.compile(r"\d+\.*\d*")
    percentage_values_replace = re.compile(r"\s*\d*\.*\d*\s*%\s*")

    def __init__(self, data: pd.DataFrame, index: int):
        """
        Initialize a Product instance from a DataFrame row.
        """
        self.id: Optional[str] = self.from_dict(data, "web-scraper-order", index)
        self.sales_country: Optional[str] = self.from_dict(data, "Sales country", index)
        self.retailer: Optional[str] = self.from_dict(data, "Retailer", index)
        self.type: Optional[str] = self.from_dict(data, "Type", index)
        self.product_details: Optional[str] = self.from_dict(data, "Product details", index)
        self.name: Optional[str] = self.from_dict(data, "Name", index)
        self.brand: Optional[str] = self.from_dict(data, "Brand", index)
        self.technologies: Optional[str] = self.from_dict(data, "Technology", index)
        self.ingredients: List[Any] = []
        self.energy: Optional[str] = self.from_dict(data, "energy", index)
        self.fat: Optional[str] = self.from_dict(data, "fat", index)
        self.carbs: Optional[str] = self.from_dict(data, "carbohydrates", index)
        self.protein: Optional[str] = self.from_dict(data, "protein", index)
        self.fiber: Optional[str] = self.from_dict(data, "fibres", index)
        self.sugar: Optional[str] = self.from_dict(data, "sugar", index)
        self.saturated_fat: Optional[str] = self.from_dict(data, "saturated fat", index)
        self.salt: Optional[str] = self.from_dict(data, "salt", index)
        self.nutri_score: Optional[Any] = None
        self.ingredients_quantified: Optional[Any] = None
        self.ingredients_quantified_uncertainty: Optional[Any] = None
        self.impact_terms: Optional[Any] = None
        self.impact_columns: Optional[Any] = None
        self.impact_factors: Optional[Any] = None
        self.impact_term_check: Optional[Any] = None
        self.ingredient_amounts_by_origin: List[Any] = []
        self.optimization_success: bool = False
        self.location_production: Optional[Any] = None
        self.origin_soy_ingredients: Optional[Any] = None
        self.origin_pea_ingredients: Optional[Any] = None
        self.origin_wheat_ingredients: Optional[Any] = None
        self.origin_other_ingredients: Optional[Any] = None
        self.FABIO_average_marginal: Optional[Any] = None
        self.activity: Optional[Any] = None
        self.LCA_results: dict = {
            "mass": pd.DataFrame(),
            "protein": pd.DataFrame(),
            "CA_all_ingredients": {},
            "CA_fraction": pd.DataFrame(),
            "CA_score": pd.DataFrame()
        }

    @staticmethod
    def from_dict(data: pd.DataFrame, column: str, index: int) -> Optional[str]:
        """
        Safely extract a value from a DataFrame cell.
        """
        value = data[column].iloc[index]
        if isinstance(value, str):
            value = value.replace("\xa0", " ").strip()
        return value
    
    def get_technologies(self) -> List[str]:
        """
        Split the technologies string into a list.
        """
        if self.technologies:
            return self.semicolon.split(self.technologies)
        return []  

    def get_ingredients(self, ingredient_str: str) -> None:
        """
        Parse and append ingredients from a string.
        """
        for raw_ingredient in self.semicolon.split(ingredient_str):
            if raw_ingredient.strip():
                ingredient = self._parse_ingredient(raw_ingredient.strip())
                self.ingredients.append(ingredient)
    
    def _parse_ingredient(self, text: str, parent: Optional[List[str]] = None) -> Any:
        """
        Recursively parse an ingredient string into an Ingredient object.
        """
        from Models.Ingredient import Ingredient  # Delayed import for circular dependency

        base, children_raw = self._split_ingredient(text)
        base, percentage = self._extract_percentage(base)

        children = []
        for child_text in children_raw:
            if child_text.strip():
                child = self._parse_ingredient(child_text.strip(), parent=base)
                children.append(child)

        return Ingredient(base, children, percentage, parent or [], ordered=True)
    
    def _split_ingredient(self, text: str) -> Tuple[str, List[str]]:
        """
        Split an ingredient string into base and children (stub implementation).
        """
        if "[" in text:
            base, children = self.square_bracket_open.split(text, maxsplit=1)
            children = re.sub(r'(\]|\]\.)$', '', children).strip()
            return base.strip(), self.comma.split(children)
        elif "(" in text:
            base, children = self.round_bracket_open.split(text, maxsplit=1)
            children = re.sub(r'(\)|\)\.|\)\]\.)$', '', children).strip()
            return base.strip(), self.underscore.split(children)
        else:
            return text.strip(), []
        
    def _extract_percentage(self, text: str) -> Tuple[str, Optional[float]]:
        """
        Extract percentage from ingredient string (stub implementation).
        """
        if "%" in text:
            value = float(self.percentage_values.findall(text)[0])
            text = self.percentage_values_replace.sub("", text)
        else:
            value = 0.0
        return text.strip(), value