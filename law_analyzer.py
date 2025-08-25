import re
from typing import List, Dict
from langchain.prompts import PromptTemplate

# --- 1. Law Reference Extractor ---
def extract_law_references(text: str) -> List[str]:
    """Extracts common Indian legal acts and sections using regex."""
    # This is a basic pattern. You can make it more comprehensive.
    patterns = [
        r"(?:Section|Sec|S\.)\s+\d+\s+of\s+the\s+[\w\s-]+(?:\s+Act)?",
        r"(?:IPC|CrPC|IEA|CPC|TPA|SARA)\s+\d+",
        r"Article\s+\d+(?:-\d+)?\s+of\s+the\s+Constitution",
        r"Hindu\s+Marriage\s+Act",
        r"Indian\s+Contract\s+Act",
        r"Penal\s+Code",
    ]
    all_references = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.I | re.S)
        all_references.extend([match.strip() for match in matches])
    return sorted(list(set(all_references)))

def get_law_explainer_prompt(law_reference: str) -> str:
    """Generates a prompt for the LLM to explain a law."""
    prompt = f"[INST] Explain the following Indian legal reference in simple, plain English. What are its main provisions or a brief summary of its purpose?\n\nReference: {law_reference}[/INST]"
    return prompt

# --- 2. Sentiment & Argument Strength Analyzer ---
def get_sentiment_analyzer_prompt(petitioner_args: str, respondent_args: str) -> str:
    """Generates a prompt for the LLM to analyze argument sentiment and strength."""
    prompt = f"""
[INST] You are an expert legal analyst. Your task is to analyze the following arguments from a legal case.
1.  **Identify the sentiment** (e.g., Aggressive, Defensive, Neutral) of each argument.
2.  **Evaluate the strength** of each argument on a scale of 1-10, with 10 being the strongest.
3.  **Provide a brief justification** for your ratings.

Petitioner's Argument: {petitioner_args}

Respondent's Argument: {respondent_args}

Provide your analysis in a structured format:
Petitioner Analysis:
- Sentiment:
- Strength:
- Justification:

Respondent Analysis:
- Sentiment:
- Strength:
- Justification:
[/INST]
"""
    return prompt