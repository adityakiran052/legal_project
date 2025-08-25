import pandas as pd
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from accelerate import Accelerator

# --- Your LLM Loading Code from the Previous Step ---
# This part is crucial and should be run first to ensure the model is ready.

model_id = "meta-llama/Llama-3.1-8B-Instruct"

# Use quantization to load the model efficiently
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

print(f"Loading tokenizer and model for {model_id}...")
tokenizer = AutoTokenizer.from_pretrained(model_id, token="hf_...") # Replace with your token
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    quantization_config=quantization_config,
    torch_dtype=torch.bfloat16,
    token="hf_..." # Replace with your token
)
print("✅ Model loaded successfully!")

# --- STEP 1: Load Your Processed Data ---
print("\nLoading processed legal case data...")
data = []
try:
    with open("all_supreme_court_cases.jsonl", 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
except FileNotFoundError:
    print("Error: all_supreme_court_cases.jsonl not found. Please run the data processing script first.")
    exit()

df = pd.DataFrame(data)
df = df.dropna(subset=['full_text']).reset_index(drop=True)
print(f"✅ Loaded {len(df)} cases for summarization.")


# --- STEP 2: Define a Summarization Function ---
def summarize_case_llama3(case_text: str, summary_type: str = "client") -> str:
    """
    Generates a summary of a legal case using Llama 3 based on a specified type.
    """
    # Define a prompt based on the summary type
    if summary_type == "client":
        system_message = "You are a legal assistant that explains complex court judgments in simple, plain English for clients without legal expertise."
        prompt_template = f"Explain the following court judgment in simple terms. Avoid legal jargon and focus on the main dispute, the court's decision, and the practical outcome.\n\nJUDGMENT TEXT:\n{case_text}"
    elif summary_type == "lawyer":
        system_message = "You are a legal summarization assistant for lawyers. Focus on the legal arguments, precedents cited, and the court's reasoning."
        prompt_template = f"Provide a detailed, bullet-point summary of the key legal arguments, the relevant laws and acts cited, and the court's reasoning for its decision in the following judgment.\n\nJUDGMENT TEXT:\n{case_text}"
    else: # Default to short summary
        system_message = "You are a concise legal summarization assistant."
        prompt_template = f"Summarize the following legal judgment in 2-3 sentences, focusing on the core legal issue and the final verdict.\n\nJUDGMENT TEXT:\n{case_text}"

    # Use Llama 3's chat template for optimal results
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt_template},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(model.device)

    # Use the same generation parameters as before
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=512 if summary_type == "lawyer" else 256, # Adjust tokens for detailed summary
            eos_token_id=terminators,
            do_sample=True,
            temperature=0.6,
            top_p=0.9
        )
    
    response = outputs[0][input_ids.shape[-1]:]
    return tokenizer.decode(response, skip_special_tokens=True)


# --- STEP 3: Use the Function on your Data ---
# Let's pick a random case from your DataFrame to summarize
sample_case_text = df.iloc[0]['full_text']
print("\n--- Generating Client-Focused Summary for a Sample Case ---")
client_summary = summarize_case_llama3(sample_case_text, summary_type="client")
print(client_summary)

print("\n--- Generating Lawyer-Focused Summary for the Same Case ---")
lawyer_summary = summarize_case_llama3(sample_case_text, summary_type="lawyer")
print(lawyer_summary)