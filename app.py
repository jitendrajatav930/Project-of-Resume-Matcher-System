import streamlit as st
import fitz  # PyMuPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page Configuration
st.set_page_config(page_title="ATS Resume Matcher", page_icon="📄", layout="centered")

# Custom CSS for design
st.markdown("""
    <style>
        body {
            background-color: white;
        }
        .main-title {
            font-size: 40px;
            color: #2c3e50;
            text-align: center;
            font-weight: bold;
            margin-bottom: 10px;
        }
        .subtitle {
            font-size: 18px;
            text-align: center;
            color: #7f8c8d;
            margin-bottom: 30px;
        }
        .stButton>button {
            background-color: #4CAF50;
            color: white;
            padding: 10px 24px;
            font-size: 16px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
        }
        .stButton>button:hover {
            background-color: #45a049;
        }
    </style>
""", unsafe_allow_html=True)

# Header Design
st.markdown("""
    <div class="main-title">🧠 AI-Powered Resume Matcher</div>
    <div class="subtitle">Upload your resume and compare it with a job description to see how well it matches!</div>
""", unsafe_allow_html=True)

# Input: Job Description
st.text_area("📝 Paste Job Description Here", key="jd_input", height=200)

# Input: Resume Upload (PDF)
resume_file = st.file_uploader("📤 Upload Your Resume (PDF only)", type=["pdf"])

# Function to extract text from PDF
def extract_text_from_pdf(pdf_file):
    text = ""
    with fitz.open(stream=pdf_file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

# Function to calculate similarity
def calculate_similarity(jd_text, resume_text):
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform([jd_text, resume_text])
    return round(float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]) * 100, 2)

# Match button
if st.button("🔍 Match Resume"):
    job_description = st.session_state.get("jd_input", "")
    if job_description and resume_file:
        with st.spinner("Analyzing resume..."):
            resume_text = extract_text_from_pdf(resume_file)
            score = calculate_similarity(job_description, resume_text)

        st.success(f"✅ Match Score: {score}%")

        # Feedback based on score
        if score >= 80:
            st.balloons()
            st.info("🎯 Great match! You're likely a strong candidate.")
        elif score >= 60:
            st.warning("⚠️ Decent match. Consider tweaking your resume.")
        else:
            st.error("❌ Poor match. Resume needs major improvements.")
    else:
        st.error("❗ Please upload a resume and paste the job description.")
