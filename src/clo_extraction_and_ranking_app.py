import streamlit as st
import fitz  # PyMuPDF
import os
import json
import yaml
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# --- INITIAL SETUP ---
load_dotenv()
st.set_page_config(page_title="CLO Alignment Analyzer", layout="wide")

def get_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

# --- PDF EXTRACTION ---
def extract_text_from_pdf(uploaded_file):
    """Extracts text from an uploaded PDF file object using PyMuPDF."""
    text = ""
    with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

# --- CORE LOGIC (Refactored for UI) ---
def hf_llm_extract(text, client, model_name):
    prompt = f"""Extract all questions and their explicitly assigned CLO from the text.
    Format strictly as a JSON list: [{{"question": "text", "assigned_clo": "CLO_ID"}}]
    If no CLO is found for a question, set "assigned_clo" to "None".
    Extract the full questions from start to end except the CLO part.
    
    Raw Text:
    {text}"""

    try:
        response = client.chat_completion(
            model=model_name,
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=3000,
            temperature=0.1
        )
        raw_response = response.choices[0].message.content
        start, end = raw_response.find("["), raw_response.rfind("]") + 1
        return json.loads(raw_response[start:end]) if start != -1 else []
    except Exception as e:
        st.error(f"Extraction Error: {e}")
        return []

def get_semantic_ratings(question, clo_map, client, model_name):
    rating_prompt = f"""Rate how well the following Question aligns with each CLO description.
    Question: "{question}"
    CLOs: {json.dumps(clo_map, indent=2)}
    Return ONLY a JSON object where keys are CLO names and values are integers 1 to 5.
    Example: {{"CLO1": 5, "CLO2": 1}}"""

    try:
        response = client.chat_completion(
            model=model_name,
            messages=[{'role': 'user', 'content': rating_prompt}],
            max_tokens=500,
            temperature=0.1
        )
        raw_content = response.choices[0].message.content
        start, end = raw_content.find("{"), raw_content.rfind("}") + 1
        return json.loads(raw_content[start:end])
    except Exception:
        return {name: 1 for name in clo_map.keys()}

# --- MAIN UI ---
def main():
    st.title("📄 CLO Mapping & Semantic Analysis")
    st.markdown("Upload a Question Paper PDF to extract questions and analyze alignment with CLOs.")

    # Load Config
    config_path = r"C:\\Users\\Ankush\\Desktop\\Projects\\CLO mapping\\clo_mapping\\config\\config.yaml"
    if not os.path.exists(config_path):
        st.error(f"Config file not found at {config_path}")
        return
    
    config = get_config(config_path)
    model_name = "meta-llama/Meta-Llama-3-70B-Instruct"
    api_token = os.getenv("HF_token")
    client = InferenceClient(token=api_token)

    # Sidebar for Config Preview
    with st.sidebar:
        st.header("Settings")
        st.info(f"Model: {model_name}")
        if st.checkbox("Show CLO Definitions"):
            st.json(config['clos'])

    # File Upload
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file is not None:
        if st.button("Process & Analyze"):
            with st.spinner("Step 1: Extracting text from PDF..."):
                raw_text = extract_text_from_pdf(uploaded_file)
            
            with st.spinner("Step 2: Identifying questions using LLM..."):
                extracted_questions = hf_llm_extract(raw_text, client, model_name)
            
            if not extracted_questions:
                st.warning("No questions detected.")
            else:
                final_results = []
                progress_bar = st.progress(0)
                
                st.subheader("Semantic Analysis Results")
                for i, item in enumerate(extracted_questions):
                    q_text = item.get("question", "").strip()
                    assigned = item.get("assigned_clo", "None")
                    
                    if q_text:
                        ratings = get_semantic_ratings(q_text, config['clos'], client, model_name)
                        res = {
                            "question": q_text,
                            "extracted_clo": assigned,
                            "semantic_alignment_ratings": ratings
                        }
                        final_results.append(res)
                        
                        # Real-time display
                        with st.expander(f"Question {i+1}"):
                            st.write(f"**Text:** {q_text}")
                            st.write(f"**Extracted CLO:** {assigned}")
                            st.write("**Alignment Scores:**", ratings)
                    
                    progress_bar.progress((i + 1) / len(extracted_questions))

                # Save Result to .txt (JSON formatted)
                output_path = config['paths']['clo_json']
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                
                json_string = json.dumps(final_results, indent=4)
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(json_string)
                
                st.success(f"Analysis complete! Saved to {output_path}")
                
                # Download button for convenience
                st.download_button(
                    label="Download Analysis (.txt)",
                    data=json_string,
                    file_name="clo_analysis.txt",
                    mime="text/plain"
                )

if __name__ == "__main__":
    main()