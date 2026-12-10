"""Phase 4: "Explain with AI" for the dashboard pages.

This is SIMPLER than the chat agent (agent.py):
- The page already knows which tool it needs, so the AI does not choose tools.
- Python runs the tool(s) FIRST. Then we send the results to the AI ONE time
  and ask: "please explain these results in simple English".

  Page -> Python tools -> results -> AI (one call, no tools) -> explanation
                                                -> number check -> page

So this is one round trip, with no tool-calling loop.
We still run the same number check as the chat, because the AI could
still invent or calculate a number.
"""

import json
from dataclasses import dataclass, field

import pandas as pd

from agent.number_check import find_unverified_numbers
from agent.tool_registry import ToolOutputs, run_tool
from agent.wording_rules import WORDING_RULES
from llm.base import LLMClient

# Which tools each page needs, and what the AI should focus on.
# We use run_tool (the same short results the chat agent gets),
# so the AI never receives the whole table, and the request stays small.
TOPICS = {
    "data_quality": {
        "tools": ["assess_data_quality"],
        "focus": "the data-quality results: missing values, duplicate rows, unexpected "
                 "values and possible outliers. Say which issues a human should review first.",
    },
    "descriptive": {
        "tools": ["baseline_table", "missing_data_summary"],
        "focus": "the baseline characteristics of the patients (each patient counted "
                 "once): the typical values and spread of the number columns, the make-up "
                 "of the category columns, and how much data is missing (say that missing "
                 "values were not filled in).",
    },
    # Part B Step 7: the Group Comparison page (needs {"group_by": ...} as tool_inputs)
    "comparison": {
        "tools": ["compare_groups"],
        "focus": "the comparison between the groups: are they similar (balanced) at "
                 "baseline? Use the SMD to say whether a difference is notable (above "
                 "0.1) and the 95% CI of the difference to say whether it could be chance. "
                 "Name the variables flagged as notable. If p-values are given, mention "
                 "them only briefly. Say that differences are not adjusted and do not show "
                 "cause and effect. Use careful words: 'unlikely to be due to chance "
                 "alone', never 'a real difference' or 'proves'. A category variable has "
                 "one SMD per value; for the whole variable use its largest SMD and say "
                 "which value it belongs to. If a group was left out (too few patients), "
                 "say so. Never use the words 'significant' or 'non-significant'.",
    },
    "report": {
        "tools": ["profile_dataset", "assess_data_quality", "baseline_table"],
        "focus": "a short overall summary for a preliminary analysis report: what the "
                 "dataset contains, the main data-quality issues, and the baseline "
                 "characteristics. Use at most 2 short paragraphs and no headings. "
                 "The full tables are already in the report, so do not repeat them.",
    },
}

EXPLAIN_PROMPT = """You are an HEOR / real-world-evidence data analysis assistant.
Below are results that Python has already calculated for a patient-level dataset.
Explain {focus}

RULES
1. Use ONLY numbers that appear in the results. Copy them exactly. Do not do any
   arithmetic (no sums, differences, ratios or new percentages). Do not add units.
2. Write simple English for a non-statistician. Keep it short (about 150 words).
3. This is EXPLORATORY. No clinical treatment advice, no predictions, no life-years,
   costs or other economic outcomes.
4. Point out problems for human review. Never say data was changed or removed.
5. Plain text only: no tables. You may use short bullet points.
6. Columns in "id_columns" (like patient_id) are identifiers. Do not call them
   categories or variables.
7. Do NOT list every number. The reader can already see the full tables.
   Pick only the 3 to 5 most important points, and say why each one matters
   for the DATA (for example, fewer values to analyse), not for patients' health.

{wording_rules}
RESULTS (JSON):
{results}
"""


@dataclass
class Explanation:
    text: str
    unverified_numbers: list = field(default_factory=list)   # numbers no tool produced


def explain(llm: LLMClient, df: pd.DataFrame, topic: str,
            variable_types: dict | None = None, dictionary: dict | None = None,
            rules: list | None = None, tool_inputs: dict | None = None) -> Explanation:
    """Run the topic's tools, then ask the AI to explain the results.

    tool_inputs: inputs for the tools (Part B Step 7), e.g. {"group_by": "diabetes"}.

    Raises LLMError if the AI service cannot be reached (the page shows it).
    """
    if topic not in TOPICS:
        raise ValueError(f"Unknown topic '{topic}'. Use one of {list(TOPICS)}.")
    settings = TOPICS[topic]

    # 1. Python calculates (the AI is not involved yet)
    results = {name: run_tool(name, tool_inputs or {}, df, ToolOutputs(), variable_types,
                              dictionary, rules)
               for name in settings["tools"]}

    # 2. One AI call, with NO tools offered: the AI can only write text
    prompt = EXPLAIN_PROMPT.format(focus=settings["focus"],
                                   wording_rules=WORDING_RULES,
                                   results=json.dumps(results, default=str))
    reply = llm.chat([{"role": "user", "content": prompt}], tools=None)
    text = reply.text or "(The AI gave an empty answer.)"

    # 3. Do not trust the AI: check every number against the tool results
    unverified = find_unverified_numbers(text, list(results.values()))
    return Explanation(text=text, unverified_numbers=unverified)


# ---------------------------------------------------------------------------
# V2 Step 5: reword ONE data-quality issue in plain English
# ---------------------------------------------------------------------------
ISSUE_PROMPT = """You are an HEOR / real-world-evidence data analysis assistant.
Python has already found ONE data-quality issue and calculated its effect.
Rewrite it in simple, friendly English for a non-statistician (about 100 words):
1. what the issue is,
2. why it matters, using the "with" and "without" numbers to show the effect,
3. the possible actions, as a short list. Do NOT choose one: the analyst decides.

RULES
1. Use ONLY numbers that appear in the issue below. Copy them exactly. Do not do any
   arithmetic (no differences, ratios or new percentages).
2. This is EXPLORATORY. No clinical advice. Never say the data was changed: nothing
   has been changed yet.
3. Plain text only: no tables.

{wording_rules}
ISSUE (JSON):
{issue}
"""


def explain_issue(llm: LLMClient, issue: dict) -> Explanation:
    """Ask the AI to REWORD one issue that Python already explained.

    The AI gets no tools and no data table: only this one issue.
    Every number in its answer is checked against the issue's own numbers.
    """
    # The page's button data ("changes") is not needed by the AI
    issue = {k: v for k, v in issue.items() if k not in ("changes", "replace_with")}
    prompt = ISSUE_PROMPT.format(wording_rules=WORDING_RULES,
                                 issue=json.dumps(issue, default=str))
    reply = llm.chat([{"role": "user", "content": prompt}], tools=None)
    text = reply.text or "(The AI gave an empty answer.)"
    return Explanation(text=text, unverified_numbers=find_unverified_numbers(text, [issue]))
