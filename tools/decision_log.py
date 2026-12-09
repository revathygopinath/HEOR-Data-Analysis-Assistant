"""The decision log (V2 Step 7): a diary of every data-quality decision.

Why: in HEOR, someone must be able to see LATER exactly what was done to the
data, by whom, and why. For example a reviewer asks: "Why does the report
have 99 patients when the file has 100?" The log answers: "Row 4 was excluded
at 10:42 because age 150 is impossible (reason typed by the analyst)."

One entry is a small dict, for example:
    {"time": "2026-12-01 10:42:05", "decision": "Applied",
     "issue": "age: unexpected value 150 (row 4)",
     "action": "Excluded row 4 from the analysis.",
     "rows": "4", "reason": "Age 150 is not possible"}

The kinds of decision:
    "Setup"       - (Part A feedback Step 5) the file was loaded, or the variable types,
                    data dictionary or cross-column rules were saved. These are not data
                    changes, but they change the RESULTS, so a reviewer must see them.
    "Applied"     - the analyst applied a change to the analysis copy
    "Kept as is"  - the analyst looked at the issue and chose NOT to change the data
    "Undone"      - the analyst took back the last applied change
    "Reset"       - the analyst went back to the original data

The log only GROWS. Undo and Reset do not delete old entries: they add a new
entry. So the full history stays, like a lab notebook.

Like every file in tools/: no Streamlit, no AI. Just plain Python.
"""

import hashlib
import io
from datetime import datetime

import pandas as pd

DECISIONS = ("Setup", "Applied", "Kept as is", "Undone", "Reset")
COLUMNS = ["time", "decision", "issue", "action", "rows", "reason"]
NO_REASON = "(no reason given)"


def make_entry(decision: str, issue: str = "", action: str = "", rows=(),
               reason: str = "", time: datetime | None = None) -> dict:
    """Build one log entry. time can be given in tests; normally it is 'now'."""
    if decision not in DECISIONS:
        raise ValueError(f"Unknown decision '{decision}'. Use one of {DECISIONS}.")
    time = time or datetime.now()
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "decision": decision,
        "issue": issue,
        "action": action,
        "rows": ", ".join(str(r) for r in rows),
        "reason": reason.strip() or NO_REASON,
    }


def fingerprint(data: bytes) -> str:
    """A SHA-256 "fingerprint" of a file: 64 letters/digits that change completely if
    even ONE character of the file changes. Two files with the same fingerprint are
    the same file. Used to prove WHICH data an analysis was run on."""
    return hashlib.sha256(data).hexdigest()


def log_as_table(entries: list[dict]) -> pd.DataFrame:
    """The log as a table, numbered 1, 2, 3 ... in the order things happened."""
    table = pd.DataFrame(entries, columns=COLUMNS)
    table.index = range(1, len(table) + 1)
    table.index.name = "no."
    return table


def log_to_excel(entries: list[dict]) -> bytes:
    """The log as an Excel file (bytes), so the user can download and keep it."""
    buffer = io.BytesIO()
    log_as_table(entries).to_excel(buffer, sheet_name="Decision log")   # uses openpyxl
    return buffer.getvalue()
