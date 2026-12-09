"""Keeps the uploaded dataset in Streamlit's memory (st.session_state).

Why: Streamlit re-runs the whole page script every time you click something.
Normal Python variables are lost on each re-run. st.session_state survives,
so the dataset uploaded on page 1 is still there on page 2.

Every page uses these three small functions instead of touching
st.session_state directly. That keeps the "where is the data stored"
decision in one file.
"""

import pandas as pd
import streamlit as st

from tools.analysis_copy import apply_changes, describe_change
from validation.consistency_rules import describe_rule
from tools.decision_log import fingerprint, make_entry

_DATA_KEY = "dataset"
_NAME_KEY = "dataset_name"


def save_dataset(df: pd.DataFrame, file_name: str) -> None:
    """Remember the uploaded table and its file name."""
    st.session_state[_DATA_KEY] = df
    st.session_state[_NAME_KEY] = file_name


def get_original_dataset() -> pd.DataFrame | None:
    """The table EXACTLY as uploaded. Nothing ever changes it."""
    return st.session_state.get(_DATA_KEY)


def get_dataset() -> pd.DataFrame | None:
    """The table to ANALYSE (V2 Step 6).

    No approved changes -> the original.
    Approved changes    -> the analysis copy = original + changes.
    Every page calls this one function, so every page analyses the same data.
    """
    original = get_original_dataset()
    changes = get_changes()
    if original is None or not changes:
        return original
    return apply_changes(original, changes)


def get_dataset_name() -> str | None:
    return st.session_state.get(_NAME_KEY)


def log_dataset_loaded(file_bytes: bytes, df: pd.DataFrame) -> None:
    """Part A feedback Step 5: write ONE 'Setup' line in the decision log when a file is
    loaded, with its fingerprint. The Upload page runs again on every click, so we
    remember what we logged last and do not write the same line twice."""
    key = (get_dataset_name(), fingerprint(file_bytes))
    if st.session_state.get(_LOGGED_KEY) == key:
        return
    st.session_state[_LOGGED_KEY] = key
    add_decision(make_entry(
        "Setup", f"Loaded {get_dataset_name()}",
        f"{len(df)} rows, {len(df.columns)} columns. File fingerprint (SHA-256): {key[1]}"))


_LOGGED_KEY = "logged_dataset"


# ---- V2: remember the uploaded FILE itself (not only the table) ----
# Why: Streamlit forgets the file in the upload box when you move to another
# page. For Excel we need the file again to switch worksheets, so we keep
# its name and bytes here. These are the ORIGINAL bytes, never changed.
_FILE_KEY = "uploaded_file"
_SHEET_KEY = "chosen_sheet"


def save_uploaded_file(file_name: str, file_bytes: bytes) -> None:
    st.session_state[_FILE_KEY] = (file_name, file_bytes)


def get_uploaded_file() -> tuple[str, bytes] | None:
    """Return (file name, file bytes) of the last upload, or None."""
    return st.session_state.get(_FILE_KEY)


def save_chosen_sheet(sheet_name: str | None) -> None:
    st.session_state[_SHEET_KEY] = sheet_name


def get_chosen_sheet() -> str | None:
    return st.session_state.get(_SHEET_KEY)


# ---- V2: the variable types the user confirmed on the Variable Setup page ----
# Saved together with the dataset name. A new dataset (or another Excel sheet)
# has other columns, so old confirmed types no longer fit and are not returned.
_TYPES_KEY = "variable_types"


def save_variable_types(types: dict) -> None:
    """types = {column name: "numerical" / "categorical" / "binary" / "date" / "id"}"""
    st.session_state[_TYPES_KEY] = (get_dataset_name(), dict(types))
    # Part A feedback Step 5: the types change every result, so log them
    add_decision(make_entry("Setup", "Variable types confirmed",
                            "; ".join(f"{c}: {t}" for c, t in types.items())))
    # The AI chat and the saved AI explanations used the OLD types, so forget them.
    # (reset_chat is defined further down in this file; Python finds it when this runs.)
    reset_chat()
    st.session_state.pop(_EXPLAIN_KEY, None)


def get_variable_types() -> dict | None:
    """The confirmed types for the CURRENT dataset, or None if not confirmed yet."""
    dataset_name, types = st.session_state.get(_TYPES_KEY, (None, None))
    if dataset_name != get_dataset_name():
        return None
    return types


# ---- V2 Step 3: the optional data dictionary (the user's own rules) ----
# Saved with the dataset name, like the variable types: another file has
# other columns, so an old dictionary does not fit it.
_DICT_KEY = "data_dictionary"


def save_dictionary(dictionary: dict | None) -> None:
    """Save the checked dictionary. None = remove it (back to no dictionary)."""
    if dictionary is None:
        st.session_state.pop(_DICT_KEY, None)
        add_decision(make_entry("Setup", "Data dictionary removed"))
    else:
        st.session_state[_DICT_KEY] = (get_dataset_name(), dictionary)
        n_rules = sum(1 for e in dictionary.values()
                      if e["allowed"] or e["min"] is not None or e["max"] is not None)
        add_decision(make_entry("Setup", "Data dictionary saved",
                                f"{len(dictionary)} column(s), {n_rules} with a rule."))
    # New rules = different quality results, so the old AI answers no longer fit.
    reset_chat()
    st.session_state.pop(_EXPLAIN_KEY, None)


def get_dictionary() -> dict | None:
    """The dictionary for the CURRENT dataset, or None if there is none."""
    dataset_name, dictionary = st.session_state.get(_DICT_KEY, (None, None))
    if dataset_name != get_dataset_name():
        return None
    return dictionary


# ---- Part A feedback Step 3: the user's cross-column rules (optional) ----
# Saved with the dataset name, like the dictionary: other data = other columns.
_RULES_KEY = "consistency_rules"


def save_rules(rules: list | None) -> None:
    """Save the checked rules. None = remove them."""
    if rules is None:
        st.session_state.pop(_RULES_KEY, None)
        add_decision(make_entry("Setup", "Cross-column rules removed"))
    else:
        st.session_state[_RULES_KEY] = (get_dataset_name(), rules)
        add_decision(make_entry("Setup", "Cross-column rules saved",
                                "; ".join(describe_rule(r) for r in rules)))
    reset_chat()                                   # new rules = new quality results
    st.session_state.pop(_EXPLAIN_KEY, None)


def get_rules() -> list | None:
    """The rules for the CURRENT dataset, or None if there are none."""
    dataset_name, rules = st.session_state.get(_RULES_KEY, (None, None))
    if dataset_name != get_dataset_name():
        return None
    return rules


# ---- V2 Step 6: the approved changes that make the analysis copy ----
# We keep only the LIST of changes (see tools/analysis_copy.py), saved with the
# dataset name. A new file or another Excel sheet starts with no changes.
_CHANGES_KEY = "data_changes"


def get_changes() -> list:
    dataset_name, changes = st.session_state.get(_CHANGES_KEY, (None, []))
    return changes if dataset_name == get_dataset_name() else []


def _save_changes(changes: list) -> None:
    st.session_state[_CHANGES_KEY] = (get_dataset_name(), changes)
    # The data changed, so the AI chat and AI explanations no longer fit
    reset_chat()
    st.session_state.pop(_EXPLAIN_KEY, None)


def add_change(change: dict, reason: str = "") -> None:
    _save_changes(get_changes() + [change])
    # Step 7: write it in the decision log too
    add_decision(make_entry("Applied", change["issue"], describe_change(change),
                            change["rows"], reason))


def undo_last_change() -> None:
    changes = get_changes()
    if not changes:
        return
    _save_changes(changes[:-1])
    last = changes[-1]
    add_decision(make_entry("Undone", last["issue"], "Took back: " + describe_change(last),
                            last["rows"]))


def reset_changes() -> None:
    """Back to the original data."""
    n = len(get_changes())
    _save_changes([])
    add_decision(make_entry("Reset", action=f"Removed all {n} change(s). "
                            "Back to the original data."))


# ---- V2 Step 7: the decision log (see tools/decision_log.py) ----
# Saved with the dataset name, like the changes. The log only grows:
# undo and reset ADD an entry, they never delete old ones.
_LOG_KEY = "decision_log"


def get_decision_log() -> list:
    dataset_name, entries = st.session_state.get(_LOG_KEY, (None, []))
    return entries if dataset_name == get_dataset_name() else []


def add_decision(entry: dict) -> None:
    st.session_state[_LOG_KEY] = (get_dataset_name(), get_decision_log() + [entry])


def data_version_note() -> str:
    """One line for the top of each analysis page: which data is analysed."""
    n = len(get_changes())
    if n == 0:
        return "Analysing: the **original data** (no changes)."
    return (f"Analysing: an **analysis copy** with {n} approved change(s). "
            "The original data is kept unchanged. See **Data Quality Changes**.")


def variable_types_note() -> str:
    """One line for the top of each analysis page: which types are being used."""
    if get_variable_types():
        return "Using the variable types you confirmed on the Variable Setup page."
    return ("Using Python's guessed variable types. Check and confirm them on the "
            "**Variable Setup** page.")


# ---- Phase 3: the AI assistant's memory for this browser session ----
_AGENT_KEY = "agent"
_AGENT_FOR_KEY = "agent_dataset_name"
_CHAT_KEY = "chat_messages"


def get_agent(make_agent):
    """Return the agent for the current dataset, making a new one if needed.

    make_agent: a function that builds a new agent (the page passes it in,
    so this file does not need to know about the LLM).
    A new dataset means a new agent and an empty chat.
    """
    if st.session_state.get(_AGENT_FOR_KEY) != get_dataset_name():
        st.session_state[_AGENT_KEY] = make_agent()
        st.session_state[_AGENT_FOR_KEY] = get_dataset_name()
        st.session_state[_CHAT_KEY] = []
    return st.session_state[_AGENT_KEY]


def get_chat_messages() -> list:
    """The chat as shown on screen: a list of dicts (role, text, charts ...)."""
    return st.session_state.setdefault(_CHAT_KEY, [])


def reset_chat() -> None:
    """Forget the agent and the chat (the dataset stays loaded)."""
    for key in (_AGENT_KEY, _AGENT_FOR_KEY, _CHAT_KEY):
        st.session_state.pop(key, None)


# ---- Phase 4: AI explanations on the dashboard pages ----
# Saved per page ("topic"), so the explanation stays when you click around.
# We also save WHICH dataset it was for: a new upload means old explanations
# no longer fit, so we do not show them.
_EXPLAIN_KEY = "explanations"


def save_explanation(topic: str, explanation) -> None:
    saved = st.session_state.setdefault(_EXPLAIN_KEY, {})
    saved[topic] = (get_dataset_name(), explanation)


def get_explanation(topic: str):
    """The saved explanation for this page and this dataset, or None."""
    dataset_name, explanation = st.session_state.get(_EXPLAIN_KEY, {}).get(topic, (None, None))
    if dataset_name != get_dataset_name():
        return None
    return explanation
