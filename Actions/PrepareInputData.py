import re
import pandas as pd
class PrepareInputData:

    @classmethod
    def run(cls,ingredient_list) -> pd.DataFrame:
        ingredient_list = cls.remove_brackets_around_percentages(ingredient_list)
        ingredient_list = cls.replace_double_brackets(ingredient_list)
        ingredient_list = cls.replace_brackets_around_single_ingredients(ingredient_list)
        ingredient_list = cls.replace_semicolon_by_comma_in_square_brackets(ingredient_list)
        ingredient_list = cls.replace_semicolon_by_underscore_in_round_brackets(ingredient_list)

        return ingredient_list

    def remove_brackets_around_percentages(ingredient_list) -> pd.DataFrame:
        
        number_in_brackets = re.compile(r"\(\d*\.*\d*\s*%\)")
        round_bracket_open = re.compile(r"\(")
        round_bracket_close = re.compile(r"\)")

        for i in range(0,len(ingredient_list)):
            pattern_match_number = number_in_brackets.findall(ingredient_list["Ingredients"][i])
            if pattern_match_number:
                for match_number in pattern_match_number:
                    match_comp_number = round_bracket_open.sub(r"\(",match_number)
                    match_comp_number = round_bracket_close.sub(r"\)",match_comp_number)
                    match_comp_number = re.compile(match_comp_number)
                    match_replacement_number = match_number[1:-1]
                    ingredient_list.loc[i,"Ingredients"] = match_comp_number.sub(match_replacement_number,ingredient_list["Ingredients"][i])
        
        return ingredient_list

    def replace_double_brackets(ingredient_list) -> pd.DataFrame:
        """
        The function replaces the outer pair of nested round brackets in the ingredient list with square brackets.
        This is done to avoid confusion when splitting the ingredients later on.
        """

        p_two_brackets_open = re.compile(r"\([^)]*\(")
        p_two_brackets_close = re.compile(r"\)[^()]*\)")
        round_bracket_open = re.compile(r"\(")
        round_bracket_close = re.compile(r"\)")

        for i in range(0,len(ingredient_list)):
            pattern_match_open = p_two_brackets_open.findall(ingredient_list["Ingredients"][i])
            pattern_match_close = p_two_brackets_close.findall(ingredient_list["Ingredients"][i])
            if pattern_match_open:
                for match_open in pattern_match_open:
                    match_comp_open = round_bracket_open.sub(r"\(",match_open)
                    match_comp_open = re.compile(match_comp_open)
                    match_replacement_open = round_bracket_open.sub(r"[",match_open,count=1)
                    ingredient_list.loc[i,"Ingredients"] = match_comp_open.sub(match_replacement_open,ingredient_list["Ingredients"][i])
            if pattern_match_close:
                for match_close in pattern_match_close:
                    match_comp_close = round_bracket_close.sub(r"\)",match_close)
                    match_comp_close = re.compile(match_comp_close)
                    match_replacement_close = ")" + round_bracket_close.sub(r"]",match_close[1:],count=1)
                    ingredient_list.loc[i,"Ingredients"] = match_comp_close.sub(match_replacement_close,ingredient_list["Ingredients"][i])

        return ingredient_list
    
    def replace_brackets_around_single_ingredients(ingredient_list) -> pd.DataFrame:
        """
        Round brackets around single ingredients (no semicolon) are replaced by swing brackets.
        """

        no_semicolon_in_brackets = re.compile(r"\([^\);]*\)")
        round_bracket_open = re.compile(r"\(")
        round_bracket_close = re.compile(r"\)")

        for i in range(0,len(ingredient_list)):
            pattern_match_no_semicolon_in_brackets = no_semicolon_in_brackets.findall(ingredient_list["Ingredients"][i])
            if pattern_match_no_semicolon_in_brackets:
                for match_no_semicolon_in_brackets in pattern_match_no_semicolon_in_brackets:
                    match_comp_no_semicolon_in_brackets = round_bracket_open.sub(r"\(",match_no_semicolon_in_brackets)
                    match_comp_no_semicolon_in_brackets = round_bracket_close.sub(r"\)",match_comp_no_semicolon_in_brackets)
                    match_comp_no_semicolon_in_brackets = re.compile(match_comp_no_semicolon_in_brackets)
                    match_replacement_brackets = "{" + match_no_semicolon_in_brackets[1:-1] + "}"
                    ingredient_list.loc[i,"Ingredients"] = match_comp_no_semicolon_in_brackets.sub(match_replacement_brackets,ingredient_list["Ingredients"][i])
        
        return ingredient_list
    
    def replace_semicolon_by_comma_in_square_brackets(ingredient_list) -> pd.DataFrame:
        """
        Semicolons in square brackets are replaced by commas to distinguish levels of nested ingredients when translating the strings into .
        """

        text_in_square_brackets = re.compile(r"\[[^\]]*\]")
        round_bracket_open = re.compile(r"\(")
        round_bracket_close = re.compile(r"\)")
        swing_bracket_open = re.compile(r"\{")
        swing_bracket_close = re.compile(r"\}")
        semicolon = re.compile(";")

        for i in range(0,len(ingredient_list)):
            pattern_match_text_in_square_brackets = text_in_square_brackets.findall(ingredient_list["Ingredients"][i])
            if pattern_match_text_in_square_brackets:
                for match_text_in_square_brackets in pattern_match_text_in_square_brackets:
                    match_comp_text_in_square_brackets = round_bracket_open.sub(r"\(",match_text_in_square_brackets[1:-1])
                    match_comp_text_in_square_brackets = round_bracket_close.sub(r"\)",match_comp_text_in_square_brackets)
                    match_comp_text_in_square_brackets = swing_bracket_open.sub(r"\{",match_comp_text_in_square_brackets)
                    match_comp_text_in_square_brackets = swing_bracket_close.sub(r"\}",match_comp_text_in_square_brackets)
                    match_comp_text_in_square_brackets = re.compile(match_comp_text_in_square_brackets)
                    match_replacement_comma = semicolon.sub(",",match_text_in_square_brackets[1:-1])
                    ingredient_list.loc[i,"Ingredients"] = match_comp_text_in_square_brackets.sub(match_replacement_comma,ingredient_list.loc[i,"Ingredients"])
        
        return ingredient_list
    
    def replace_semicolon_by_underscore_in_round_brackets(ingredient_list) -> pd.DataFrame:
        """
        Semicolons in round brackets are replaced by underscores to distinguish levels of nested ingredients later on.
        """

        text_in_round_brackets = re.compile(r"\([^\)]*\)")
        semicolon_comma = re.compile(r"[;,]")

        for i in range(0,len(ingredient_list)):
            pattern_match_text_in_round_brackets = text_in_round_brackets.findall(ingredient_list["Ingredients"][i])
            if pattern_match_text_in_round_brackets:
                for match_text_in_round_brackets in pattern_match_text_in_round_brackets:
                    match_comp_text_in_round_brackets = re.compile(match_text_in_round_brackets[1:-1])
                    match_replacement_underscore = semicolon_comma.sub(r"_",match_text_in_round_brackets[1:-1])
                    ingredient_list.loc[i,"Ingredients"] = match_comp_text_in_round_brackets.sub(match_replacement_underscore,ingredient_list.loc[i,"Ingredients"])
        
        return ingredient_list