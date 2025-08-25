# Assuming you have the 'parse_case' function from the previous response.
# Copy-paste your refined version of parse_case here.

import pdfplumber
import re
import json
import os
from tqdm import tqdm
import logging
from typing import Dict, Any, Optional

# Set up logging to track errors without stopping the script
logging.basicConfig(filename='parsing_errors.log', level=logging.ERROR,
                    format='%(asctime)s - %(levelname)s - %(message)s')

def clean_raw_text(text: str) -> str:
    """Basic cleaning of text extracted from PDF."""
    text = re.sub(r'[_|~—]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    return text

def parse_case(pdf_path: str) -> Optional[Dict[str, Any]]:
    """Extract structured case info from a legal judgment PDF."""
    case_data: Dict[str, Any] = {
        "case_id": os.path.basename(pdf_path).replace(".PDF", "").replace(".pdf", ""),
        "case_title": None,
        "court": "Supreme Court of India",
        "date": None,
        "bench": [],
        "petitioner": None,
        "respondent": None,
        "laws_cited": [],
        "arguments": {"petitioner": None, "respondent": None},
        "verdict": None,
        "case_type": None,
        "full_text": None
    }
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            raw_text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    raw_text += page_text + "\n"

        if not raw_text.strip():
            logging.warning(f"⚠️ Skipping empty file: {pdf_path}")
            return None

        cleaned_text = clean_raw_text(raw_text)
        case_data["full_text"] = cleaned_text

        # --- Your Regex Patterns Here ---
        # You will need to fine-tune these patterns based on your data.
        # This section is the core of your information extraction.
        
        # Example for Case Title
        title_match = re.search(r"^\s*([A-Z\s\.\-]+)\s+V(?:ERUS|S)\s+([A-Z\s\.\-]+)", cleaned_text, re.I | re.MULTILINE)
        if title_match:
            case_data["case_title"] = f"{title_match.group(1).strip()} vs {title_match.group(2).strip()}"

        # Example for Date of Judgment
        date_patterns = [
            r"DATE OF JUDGMENT:\s*(\d{1,2}/\d{1,2}/\d{2,4})", 
            r"Dated:\s*(\d{1,2}\s+\w+\s+\d{4})"
        ]
        for pattern in date_patterns:
            date_match = re.search(pattern, cleaned_text, re.I)
            if date_match:
                case_data["date"] = date_match.group(1).strip()
                break

        # Example for Petitioner & Respondent
        pet_match = re.search(r"(?:PETITIONER|APPELLANT):\s*([\w\s\.\-]+)", cleaned_text, re.I)
        res_match = re.search(r"(?:RESPONDENT):\s*([\w\s\.\-]+)", cleaned_text, re.I)
        if pet_match:
            case_data["petitioner"] = pet_match.group(1).strip()
        if res_match:
            case_data["respondent"] = res_match.group(1).strip()

        # Example for Laws Cited
        laws = re.findall(
            r"(?:IPC|CrPC|Evidence Act|Constitution of India|Companies Act)\s*(?:\d+)?(?:\s*Section\s*\d+)?",
            cleaned_text, re.I
        )
        case_data["laws_cited"] = list(set([law.strip() for law in laws]))
        
        # Example for Verdict
        verdict_patterns = [
            r"(?:Held|ORDER|FINAL ORDER)\s*[:.]?\s*(.*?)(?:\n[A-Z][A-Z\s]+:|\Z)",
            r"(appeal|petition)\s+is\s+(allowed|dismissed|rejected)"
        ]
        for pattern in verdict_patterns:
            verdict_match = re.search(pattern, cleaned_text, re.S | re.I)
            if verdict_match:
                case_data["verdict"] = verdict_match.group(0).strip()
                break
        
        # Example for Case Type
        if any("IPC" in law or "CrPC" in law for law in case_data["laws_cited"]):
            case_data["case_type"] = "Criminal"
        elif any("Article" in law or "Constitution" in law for law in case_data["laws_cited"]):
            case_data["case_type"] = "Constitutional"
        else:
            case_data["case_type"] = "Civil/Other"

        return case_data

    except Exception as e:
        logging.error(f"❌ Error parsing {pdf_path}: {e}", exc_info=True)
        return None


def process_all_folders(root_folder: str, output_file: str = "all_supreme_court_cases.jsonl"):
    """
    Traverses a root folder, finds all PDFs in subdirectories,
    parses each case, and saves the structured data to a single JSONL file.
    """
    all_pdf_paths = []
    
    # os.walk() generates the file names in a directory tree
    for dirpath, dirnames, filenames in os.walk(root_folder):
        for filename in filenames:
            if filename.lower().endswith('.pdf'):
                all_pdf_paths.append(os.path.join(dirpath, filename))

    if not all_pdf_paths:
        print(f"⚠️ No PDF files found in the specified root folder: {root_folder}")
        return

    print(f"✅ Found {len(all_pdf_paths)} PDF files to process.")
    
    with open(output_file, "w", encoding="utf-8") as out_f:
        for pdf_path in tqdm(all_pdf_paths, desc="Processing Cases"):
            # You can extract the year from the path if needed
            year = os.path.basename(os.path.dirname(pdf_path))
            case_data = parse_case(pdf_path)
            
            if case_data:
                # Add the year to the case data for analysis
                case_data['year'] = year
                out_f.write(json.dumps(case_data, ensure_ascii=False) + "\n")

    print(f"\n✅ Finished! All parsed data saved in {output_file}")


# 🔹 Run the batch parser for all folders
if __name__ == "__main__":
    # This is the path to your main directory containing year folders
    root_directory = "supreme_court_judgments"
    
    if not os.path.isdir(root_directory):
        print(f"Error: Root directory '{root_directory}' not found. Please create it and place your year folders inside.")
    else:
        process_all_folders(root_directory)