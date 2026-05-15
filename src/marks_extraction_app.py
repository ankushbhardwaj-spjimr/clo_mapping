import streamlit as st
import yaml
import json
import os
import fitz  # PyMuPDF
from pydantic import BaseModel
from typing import List, Optional
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# --- 1. Pydantic Schema ---
class Question(BaseModel):
    question_number: str
    text_preview: str
    marks: Optional[float]

class SubSection(BaseModel):
    sub_section_name: str
    sub_section_total_marks: Optional[float]
    questions: List[Question]

class Section(BaseModel):
    section_name: str
    section_total_marks: Optional[float]
    sub_sections: Optional[List[SubSection]] = None
    questions: Optional[List[Question]] = None

class ExamPaper(BaseModel):
    total_marks: Optional[float]
    sections: List[Section]

# --- 2. Helper Functions ---
def extract_text_from_pdf(uploaded_file):
    """Extracts text using PyMuPDF."""
    with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
        text = ""
        for page in doc:
            text += page.get_text()
    return text

def process_with_llm(paper_text, config, hf_token):
    """Calls Hugging Face using the Llama-3-70B-Instruct model."""
    client = InferenceClient(model=config['hf_model_settings']['name'], token=hf_token)
    json_schema = ExamPaper.model_json_schema()
    
    # Llama 3 Prompt Format
    # prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
    # You are an expert exam paper analyzer. Extract the structure from the provided text into a valid JSON format based on the provided schema. 
    # Return ONLY raw JSON code. Do not explain your reasoning.<|eot_id|>
    # <|start_header_id|>user<|end_header_id|>
    
    # LOGIC RULES:
    # 1. Identify 'total_marks' for the whole paper.
    # 2. Grouping: 
    #    - If a Section contains Subsections, create a 'sub_sections' list.
    #    - If questions are direct, use the 'questions' list.
    
    # SCHEMA:
    # {json.dumps(json_schema, indent=2)}

    # TEXT TO ANALYZE:
    # {paper_text}
    # <|eot_id|>
    # <|start_header_id|>assistant<|end_header_id|>"""
    prompt = f"""
    You are an expert exam paper analyzer. Extract the structure from the provided text into a valid JSON format.
    
    LOGIC RULES:
    1. Identify 'total_marks' for the whole paper.
    2. Grouping: 
       - If a Section contains clear Subsections (e.g., "Part A", "Group 1"), create a 'sub_sections' list.
       - If a Section contains questions directly, put them in the 'questions' list at the Section level.
       - Do not create empty lists; if a Section has 'sub_sections', the Section-level 'questions' should be null/omitted.
    3. Extract total marks for each Section and Subsection if mentioned.
    4. For each individual question, extract the 'question_number' and 'marks'.
    
    SCHEMA:
    {json.dumps(json_schema, indent=2)}

    TEXT TO ANALYZE:
    {paper_text}

    Return ONLY the raw JSON object. No conversational filler, no markdown formatting.
    """
    
    # Using text_generation for better control over the output
    # response = client.text_generation(
    #     prompt,
    #     max_new_tokens=config['hf_model_settings'].get('max_tokens', 4000),
    #     temperature=0.01, # Set very low for strict JSON adherence
    #     stop_sequences=["<|eot_id|>"]
    # )

    response = client.chat_completion(
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=config['hf_model_settings'].get('max_tokens', 3000),
            temperature=0.1
        )

    response = response.choices[0].message.content
    print(response)
    
    # Robust JSON Cleaning
    start_idx = response.find('{')
    end_idx = response.rfind('}')
    
    if start_idx == -1 or end_idx == -1:
        raise ValueError("The model failed to return a valid JSON structure.")

    clean_json = response[start_idx : end_idx + 1]
    return ExamPaper.model_validate_json(clean_json)

# --- 3. Streamlit UI ---
def main():
    st.set_page_config(page_title="Exam Paper Parser", page_icon="📝")
    st.title("📝 AI Exam Paper Analyzer")
    st.markdown("Upload a PDF to extract structure and marks automatically.")

    # Sidebar for Config/Secrets
    with st.sidebar:
        st.header("Settings")
        hf_token = st.text_input("Hugging Face Token", type="password")
        model_name = st.selectbox("Model", ["mistralai/Mixtral-8x7B-Instruct-v0.1", "meta-llama/Llama-3-70b-chat-hf"])
        
    uploaded_file = st.file_uploader("Choose a Question Paper PDF", type="pdf")

    if uploaded_file and hf_token:
        if st.button("Extract and Analyze"):
            with st.spinner("Extracting text and analyzing structure..."):
                try:
                    # Step 1: PDF Extraction
                    raw_text = extract_text_from_pdf(uploaded_file)
                    
                    # Step 2: LLM Processing
                    # config = {'hf_model_settings': {'name': model_name}}
                    config_file_path = r"C:\\Users\\Ankush\\Desktop\\Projects\\CLO mapping\\clo_mapping\\config\\config.yaml"
                    with open(config_file_path, 'r') as f:
                        config = yaml.safe_load(f)
                    parsed_data = process_with_llm(raw_text, config, hf_token)
                    
                    # Step 3: Generate Summary String
                    summary = f"--- EXTRACTION SUMMARY ---\n"
                    summary += f"Total Marks: {parsed_data.total_marks}\n"
                    for sec in parsed_data.sections:
                        type_info = f"{len(sec.sub_sections)} subsections" if sec.sub_sections else f"{len(sec.questions or [])} questions"
                        summary += f"Section: {sec.section_name} ({type_info})\n"
                    summary += "--------------------------\n"

                    # Display Results
                    st.success("Processing Complete!")
                    st.text(summary)
                    
                    with st.expander("View Full JSON Data"):
                        st.json(parsed_data.model_dump())

                    # Step 4: Save to File
                    final_output = f"{summary}\n\nJSON DATA:\n{json.dumps(parsed_data.model_dump(), indent=4)}"
                    
                    # Provide Download Button
                    st.download_button(
                        label="Download Summary & JSON (.txt)",
                        data=final_output,
                        file_name="paper_analysis.txt",
                        mime="text/plain"
                    )

                except Exception as e:
                    st.error(f"An error occurred: {e}")
    elif not hf_token:
        st.warning("Please enter your Hugging Face token in the sidebar.")

if __name__ == "__main__":
    main()