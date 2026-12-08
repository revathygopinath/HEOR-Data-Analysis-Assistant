"""One "card" per data-quality issue, shown on the Data Quality page.

Each card shows what Python worked out (tools/quality_issues.py):
  - why it matters
  - the effect on the results: WITH and WITHOUT the problem rows, side by side
  - the possible actions (a fixed list; the analyst decides)
  - a box for the analyst's reason (Step 7: it goes into the decision log)
and an optional button to let the AI reword it in plain English.

This file only SHOWS things. All numbers come from Python.
"""

import pandas as pd
import streamlit as st

import llm                      # we call llm.get_llm_client() so tests can swap in a fake AI
from agent.explainer import explain_issue
from llm import LLMError
from tools.analysis_copy import describe_change
from tools.decision_log import make_entry
from tools.quality_issues import ACTIONS
from workflow.session import add_change, add_decision, get_explanation, save_explanation

# Actions that need no data change, but can still be RECORDED as a decision
_KEEP_ACTIONS = (ACTIONS["keep"], ACTIONS["keep_missing"], ACTIONS["keep_dates"])


def show_issue_card(issue: dict) -> None:
    with st.expander(f"Issue {issue['id']}: {issue['title']}"):
        st.markdown("**Why it matters**")
        st.write(issue["why"])

        st.markdown("**Effect on the results** (calculated by Python)")
        # Most issues compare WITH vs WITHOUT the problem rows. A spelling issue
        # compares NOW vs AFTER STANDARDISING, so it brings its own labels.
        now_label, after_label = issue.get("impact_labels",
                                           ("with these rows (now)", "without these rows"))
        impact = pd.DataFrame(issue["impact"]).rename(columns={
            "with": now_label, "without": after_label})
        # Mixed numbers and text in one column: show everything as text
        st.dataframe(impact.astype(str), hide_index=True, width="stretch")

        st.markdown("**What could be done** (you decide)")
        # Step 7: the reason is saved in the decision log with your choice
        reason_key = f"reason_{issue['id']}"
        reason = st.text_input("Your reason (saved in the decision log; needed to exclude rows)",
                               key=reason_key)
        for k, action in enumerate(issue["actions"]):
            change = issue["changes"].get(action)
            if change is None and action not in _KEEP_ACTIONS:
                # "Check the source": something a human does outside the app
                st.markdown(f"- {action}")
                continue
            left, right = st.columns([4, 1])
            left.markdown(f"- {action}")
            if change is None:
                # "Keep it": the data does not change, but we record the decision
                if right.button("Record", key=f"keep_{issue['id']}_{k}"):
                    add_decision(make_entry("Kept as is", issue["title"], action,
                                            issue["row_numbers"], reason))
                    st.session_state.pop(reason_key, None)   # empty the box for next time
                    st.toast("Saved in the decision log: kept as is.")
                    st.rerun()
                continue
            # Step 6: apply this action to the ANALYSIS COPY (never to the original)
            if right.button("Apply", key=f"apply_{issue['id']}_{k}"):
                if change["action"] == "exclude_rows" and not reason.strip():
                    # Leaving patients out is a big step, so a reason is required
                    st.error("Please type a reason before excluding rows.")
                    continue
                add_change(change, reason)       # also writes the decision log
                st.session_state.pop(reason_key, None)
                st.toast(describe_change(change))
                st.rerun()            # run the page again, now with the analysis copy
        st.caption("'Apply' changes only the analysis copy. Your original data is kept, "
                   "and you can undo or reset on the **Data Quality Changes** page. "
                   "'Record' changes nothing; it only notes your decision in the log.")

        _ai_rewording(issue)


def _ai_rewording(issue: dict) -> None:
    """Optional: the AI rewrites this card in friendlier English. It never makes numbers."""
    topic = f"issue_{issue['id']}"
    if st.button("Explain this issue in plain English (AI)", key=f"explain_{topic}"):
        with st.spinner("Asking the AI..."):
            try:
                # We save the title too, so an old explanation is never shown for a new issue
                save_explanation(topic, (issue["title"], explain_issue(llm.get_llm_client(), issue)))
            except LLMError as err:
                st.error(str(err))

    saved = get_explanation(topic)
    if saved and saved[0] == issue["title"]:
        explanation = saved[1]
        st.caption("AI wording (exploratory). Every number was checked against the Python "
                   "results above.")
        st.info(explanation.text)
        if explanation.unverified_numbers:
            st.warning("Please check these numbers. They are not in the Python results: "
                       + ", ".join(explanation.unverified_numbers))
