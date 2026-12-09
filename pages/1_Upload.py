"""Upload page: the user picks a CSV or Excel file, we check it, then remember it.

For Excel, one file can hold many worksheets (tabs). We list them and the
user chooses the one with the patient data.

Streamlit empties the upload box when you leave this page. So we keep the
file itself in session memory (workflow/session.py). When you come back,
the worksheet list is still here and you can switch tabs without uploading again.
"""

import streamlit as st

from validation.file_checks import (ALLOWED_EXTENSIONS, FileCheckError, is_excel,
                                    list_excel_sheets, load_table)
from workflow.session import (get_chosen_sheet, get_uploaded_file, log_dataset_loaded,
                              save_chosen_sheet, save_dataset, save_uploaded_file)

st.title("Upload your dataset")
st.info("Please upload synthetic or de-identified data only. No real patient names or IDs.")

uploaded = st.file_uploader("Choose a CSV or Excel (.xlsx) file", type=list(ALLOWED_EXTENSIONS))

# A NEW upload replaces the remembered file.
if uploaded is not None and get_uploaded_file() != (uploaded.name, uploaded.getvalue()):
    save_uploaded_file(uploaded.name, uploaded.getvalue())
    save_chosen_sheet(None)               # new file: no sheet chosen yet

remembered = get_uploaded_file()          # the new upload, or the one from before

if remembered is not None:
    file_name, file_bytes = remembered
    if uploaded is None:
        st.caption(f"Using the file you uploaded earlier: **{file_name}**. "
                   "Upload a different file above to replace it.")
    try:
        sheet = None
        if is_excel(file_name):
            sheets = list_excel_sheets(file_name, file_bytes)
            # Start the dropdown on the sheet chosen last time (if any)
            previous = get_chosen_sheet()
            start = sheets.index(previous) if previous in sheets else 0
            sheet = st.selectbox(
                "This Excel file has these worksheets. Which one holds the patient data?",
                sheets, index=start,
            )
            save_chosen_sheet(sheet)
        df = load_table(file_name, file_bytes, sheet)
    except FileCheckError as err:
        st.error(str(err))          # show a friendly message, do not crash
    else:
        # The sheet name is part of the dataset name, so the report and the
        # AI chat know exactly which table was used.
        name = f"{file_name} (sheet: {sheet})" if sheet else file_name
        save_dataset(df, name)
        log_dataset_loaded(file_bytes, df)    # Step 5: first line of the decision log
        st.success(f"Loaded **{name}**: {len(df)} rows and {len(df.columns)} columns.")
        st.write("Go to the **Preview** page to check this is the right table.")
