"""One "card" per data-quality issue, shown on the Data Quality page.

Each card shows what Python worked out (tools/quality_issues.py):
  - why it matters
  - the effect on the results: WITH and WITHOUT the problem rows, side by side
  - the possible actions (a fixed list; the analyst decides)
and an optional button to let the AI reword it in plain English.

This file only SHOWS things. All numbers come from Python.
"""

import pandas as pd
import streamlit as st

import llm                      # we call llm.get_llm_client() so tests can swap in a fake AI
from agent.explainer import explain_issue
from llm import LLMError
from tools.analysis_copy import describe_change
from workflow.session import add_change, get_explanation, save_explanation


def show_issue_card(issue: dict) -> None:
    with st.expander(f"Issue {issue['id']}: {issue['title']}"):
        st.markdown("**Why it matters**")
        st.write(issue["why"])

        st.markdown("**Effect on the results** (calculated by Python)")
        impact = pd.DataFrame(issue["impact"]).rename(columns={
            "with": "with these rows (now)", "without": "without these rows"})
        # Mixed numbers and text in one column: show everything as text
        st.dataframe(impact.astype(str), hide_index=True, width="stretch")

        st.markdown("**What could be done** (you decide)")
        for k, action in enumerate(issue["actions"]):
            change = issue["changes"].get(action)
            if change is None:
                # "Check the source" / "Keep it": things a human does, not data changes
                st.markdown(f"- {action}")
                continue
            left, right = st.columns([4, 1])
            left.markdown(f"- {action}")
            # Step 6: apply this action to the ANALYSIS COPY (never to the original)
            if right.button("Apply", key=f"apply_{issue['id']}_{k}"):
                add_change(change)
                st.toast(describe_change(change))
                st.rerun()            # run the page again, now with the analysis copy
        st.caption("'Apply' changes only the analysis copy. Your original data is kept, "
                   "and you can undo or reset on the **Data Quality Changes** page.")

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
