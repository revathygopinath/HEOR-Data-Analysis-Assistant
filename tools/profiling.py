"""Tool 1: Dataset Profiling.

Answers the question "What is in this table?"
- how many rows and columns
- the column names and their data types
- which columns are numbers, which are categories, and which are IDs
- a few sample rows

Rules for every tool in this folder:
1. Take a pandas DataFrame in, give a plain Python dict out.
   (A plain dict is easy to show in Streamlit, save in a report,
   and, in Phase 3, send to the LLM as JSON.)
2. Never change the DataFrame we are given.
3. No Streamlit and no LLM code here.
"""

import pandas as pd

# V2: the variable types come from ONE place (tools/variable_types.py):
# the user's confirmed types if there are any, otherwise Python's guesses.
from tools.variable_types import GROUP_TYPES, NUMBER_TYPES, columns_of_type, resolve_types


def profile_dataset(df: pd.DataFrame, sample_rows: int = 5,
                    variable_types: dict | None = None) -> dict:
    """Return a short description of the dataset.

    variable_types: the types the user confirmed on the Variable Setup page.
    None = not confirmed yet, so Python's guesses are used.
    """
    types = resolve_types(df, variable_types)

    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        # str(dtype) turns pandas types like int64 into plain text "int64"
        "column_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "variable_types": types,
        "types_source": "confirmed by the user" if variable_types else "guessed by Python",
        "numeric_columns": columns_of_type(types, *NUMBER_TYPES),
        # binary (Yes/No) columns are counted like categories, so they are listed here too
        "categorical_columns": columns_of_type(types, *GROUP_TYPES),
        "date_columns": columns_of_type(types, "date"),
        "id_columns": columns_of_type(types, "id"),
        # to_dict("records") gives a list of rows, each row a dict
        "sample_records": df.head(sample_rows).to_dict(orient="records"),
    }
