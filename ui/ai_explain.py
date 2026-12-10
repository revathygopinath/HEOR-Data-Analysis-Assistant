"""The "Explain with AI" box, shared by several pages.

Why a separate folder (ui/) and not pages/? Streamlit turns EVERY file in
pages/ into a page in the left menu. A helper that several pages share
must live somewhere else.
"""

import streamlit as st

from agent.explainer import Explanation, explain
import llm                      # we call llm.get_llm_client() so tests can swap in a fake AI
from llm import LLMError
from workflow.session import (get_dataset, get_dictionary, get_explanation, get_rules,
                              get_variable_types, save_explanation)

LABEL = ("AI explanation (exploratory). Written by an AI from the Python results above. "
         "Every number was checked automatically, but please review it.")


def show_ai_explanation(topic: str, tool_inputs: dict | None = None) -> Explanation | None:
    """Draw the button and the saved explanation. Returns the explanation (or None).

    tool_inputs (Part B Step 7): inputs for the topic's tool, e.g. {"group_by": "sex"}.
    The explanation is saved per input, so a new group needs a new explanation."""
    st.subheader("AI explanation")
    saved_as = topic + (f":{sorted(tool_inputs.items())}" if tool_inputs else "")

    if st.button("Explain with AI", key=f"explain_{topic}"):
        with st.spinner("Asking the AI to explain the results..."):
            try:
                save_explanation(saved_as, explain(llm.get_llm_client(), get_dataset(), topic,
                                                   get_variable_types(), get_dictionary(),
                                                   get_rules(), tool_inputs))
            except LLMError as err:            # no key, no internet, free limit reached ...
                st.error(str(err))

    explanation = get_explanation(saved_as)
    if explanation is None:
        st.caption("Click the button to get a plain-English explanation. "
                   "This uses your free Groq limit.")
        return None

    st.caption(LABEL)
    st.info(explanation.text)
    if explanation.unverified_numbers:
        st.warning("Please check these numbers. They did not come from any tool: "
                   + ", ".join(explanation.unverified_numbers))
    return explanation
