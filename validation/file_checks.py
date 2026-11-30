"""Checks that an uploaded file is a real, readable table before we use it.

V1 accepted only CSV. V2 also accepts Excel (.xlsx), where the user picks
which worksheet (tab) to use.

This file does NOT import Streamlit. It only takes the file's name and bytes,
so we can test it with pytest and reuse it later (for example by an agent).
"""

import io
import zipfile

import pandas as pd

from config.settings import MAX_FILE_SIZE_MB

# The file types we accept, in one place. The Upload page uses this list too.
ALLOWED_EXTENSIONS = ("csv", "xlsx")


class FileCheckError(Exception):
    """Raised when the uploaded file fails a check. The message is shown to the user."""


# ---------------------------------------------------------------------------
# Small shared checks (used by both CSV and Excel)
# ---------------------------------------------------------------------------

def _check_size(file_bytes: bytes) -> None:
    """The file must not be empty or too big."""
    if len(file_bytes) == 0:
        raise FileCheckError("The file is empty.")
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise FileCheckError(
            f"The file is {size_mb:.1f} MB. The limit is {MAX_FILE_SIZE_MB} MB."
        )


def _check_table(df: pd.DataFrame) -> pd.DataFrame:
    """Checks on the table itself, after pandas has read it."""

    # It must have at least one row of data
    if df.empty:
        raise FileCheckError("The table has column names but no data rows.")

    # Column names must be unique
    # (pandas renames a repeated "age" to "age.1", so we look for that pattern)
    renamed = [c for c in df.columns if isinstance(c, str) and "." in c
               and c.rsplit(".", 1)[0] in df.columns and c.rsplit(".", 1)[1].isdigit()]
    if renamed:
        raise FileCheckError(f"Some column names are repeated: {renamed}")

    # Every column must have a name. pandas calls a blank header "Unnamed: 3".
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed:
        raise FileCheckError(
            f"{len(unnamed)} column(s) have no name in the header row. "
            "Please give every column a name."
        )

    # Note: we do NOT change or delete any patient records here.
    return df


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def load_csv(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    """Run the CSV checks one by one and return a DataFrame if all pass."""

    if not file_name.lower().endswith(".csv"):
        raise FileCheckError("Please upload a .csv file.")

    _check_size(file_bytes)

    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except UnicodeDecodeError:
        raise FileCheckError("The file is not plain text. Please save it as CSV (UTF-8).")
    except pd.errors.EmptyDataError:
        raise FileCheckError("The file has no columns.")
    except pd.errors.ParserError as err:
        raise FileCheckError(f"The CSV could not be read: {err}")

    return _check_table(df)


# ---------------------------------------------------------------------------
# Excel (.xlsx)
# ---------------------------------------------------------------------------

def _open_workbook(file_name: str, file_bytes: bytes) -> pd.ExcelFile:
    """Open an .xlsx file. pandas uses the openpyxl library underneath."""

    lower = file_name.lower()
    if lower.endswith(".xls"):
        raise FileCheckError(
            "This is the old Excel format (.xls). "
            "Please open it in Excel and use 'Save As' > .xlsx."
        )
    if not lower.endswith(".xlsx"):
        raise FileCheckError("Please upload a .xlsx file.")

    _check_size(file_bytes)

    try:
        return pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl")
    except (zipfile.BadZipFile, KeyError, ValueError, OSError):
        # An .xlsx is really a zip folder inside. If it is not a valid zip,
        # the file is broken, renamed, or password-protected.
        raise FileCheckError(
            "The Excel file could not be opened. It may be damaged or "
            "password-protected. Please save a fresh copy as .xlsx."
        )


def list_excel_sheets(file_name: str, file_bytes: bytes) -> list[str]:
    """Return the worksheet (tab) names in the file, in workbook order."""
    workbook = _open_workbook(file_name, file_bytes)
    sheets = list(workbook.sheet_names)
    if not sheets:
        raise FileCheckError("The Excel file has no worksheets.")
    return sheets


def load_excel(file_name: str, file_bytes: bytes, sheet_name: str) -> pd.DataFrame:
    """Read ONE worksheet and run the same table checks as for CSV.

    We assume the first row of the sheet holds the column names
    (the same assumption as for CSV).
    """
    workbook = _open_workbook(file_name, file_bytes)

    if sheet_name not in workbook.sheet_names:
        raise FileCheckError(
            f"There is no worksheet called '{sheet_name}'. "
            f"The worksheets are: {workbook.sheet_names}"
        )

    try:
        df = workbook.parse(sheet_name)
    except Exception as err:          # openpyxl can raise many error types
        raise FileCheckError(f"The worksheet '{sheet_name}' could not be read: {err}")

    if len(df.columns) == 0:
        raise FileCheckError(f"The worksheet '{sheet_name}' is empty.")

    return _check_table(df)


# ---------------------------------------------------------------------------
# One entry point for the Upload page
# ---------------------------------------------------------------------------

def is_excel(file_name: str) -> bool:
    return file_name.lower().endswith(".xlsx")


def load_table(file_name: str, file_bytes: bytes, sheet_name: str | None = None) -> pd.DataFrame:
    """Load a CSV or an Excel worksheet. The page does not need to know which.

    For Excel, sheet_name is required (the page asks the user to choose it).
    """
    if is_excel(file_name):
        if sheet_name is None:
            raise FileCheckError("Please choose a worksheet.")
        return load_excel(file_name, file_bytes, sheet_name)
    if file_name.lower().endswith(".csv"):
        return load_csv(file_name, file_bytes)
    raise FileCheckError("Please upload a .csv or .xlsx file.")
