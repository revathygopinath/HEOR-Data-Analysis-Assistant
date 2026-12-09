"""All app settings live here, so you change them in one place."""

import os

from dotenv import load_dotenv

# load_dotenv() reads the file ".env" (if it exists) and puts each line
# into the computer's environment variables. The key never appears in our code.
load_dotenv()

APP_TITLE = "HEOR Data Analysis Assistant"

# Part A feedback Step 5: the app's name and version, written into every
# decision log and analysis package, so anyone can see WHICH version made it.
# Change the version when you release a new one (MAJOR.MINOR.PATCH).
APP_NAME = "SHREE"
APP_VERSION = "2.2.0"     # Part B: 2.2 (2.1 = Part A feedback)

# Part B Step 6: show p-values on the Group Comparison page by default?
# False = SMD + confidence intervals only (common RWE practice for comparing groups at
# baseline; p-values mostly depend on the number of patients). The tests still run, and
# the page has a tick box to show them. Change to True if the reviewer prefers p-values.
SHOW_P_VALUES = False

# Biggest CSV we accept, in megabytes. Keeps the app fast on a laptop.
MAX_FILE_SIZE_MB = 20

# How many rows to show on the Preview page by default.
PREVIEW_ROWS = 10

# ---- LLM settings (Phase 3) ----
# The secret key comes from .env. If it is missing we get None (no crash here).
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Which Groq model to use. Checked on Groq's models page in Nov 2026:
# gpt-oss-120b is a "production" model that supports tool calling.
# (Older tutorials use llama-3.3-70b-versatile. Groq has switched that one off.)
# You can change the model in .env without touching code.
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
