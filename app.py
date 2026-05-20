import streamlit as st
import spacy
import pandas as pd
import fitz
import re
import json
import os
import matplotlib.pyplot as plt
import google.generativeai as genai
@st.cache_resource
def load_model():
    return spacy.load(r"model/model-best")


nlp = load_model()


genai.configure(api_key="AIzaSyC9oAjL_c-gQOmZ6i7LhWJuzbGX2GMQN-w")

generation_config = {
    "temperature": 1,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 4000,
    "response_mime_type": "text/plain",
}

gemini_model = genai.GenerativeModel(
    model_name="models/gemini-2.5-flash-lite",
    generation_config=generation_config,
)

from sentence_transformers import SentenceTransformer, util

from docx import Document
from PIL import Image
import pytesseract

# =====================================================
# TESSERACT
# =====================================================

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


st.set_page_config(
    page_title="AI Resume Analyzer",
    layout="wide"
)

# =====================================================
# SESSION STATE
# =====================================================

if "results" not in st.session_state:
    st.session_state.results = []

if "best_cv" not in st.session_state:
    st.session_state.best_cv = None

if "df" not in st.session_state:
    st.session_state.df = None

if "job_description" not in st.session_state:
    st.session_state.job_description = ""
if "uploaded_cv_data" not in st.session_state:
    st.session_state.uploaded_cv_data = None    

# =====================================================
# SIDEBAR MENU
# =====================================================

st.sidebar.markdown("""
<div class="sidebar-logo">

<h1>🤖 AI Resume</h1>
<h2>Analyzer</h2>

</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("<br>", unsafe_allow_html=True)

menu = st.sidebar.radio(
    "📂 Navigation",
    [
        "🏠 Home",
        "📄 Entity Extraction",
        "📊 CV Ranking",
        "🎤 Interview Questions"
    ]
)
# =====================================================
# CSS
# =====================================================


st.markdown("""
<style>

/* =====================================================
GLOBAL
===================================================== */

.stApp{
    background:#eef2f7;
}

html, body, [class*="css"]{
    font-family:'Segoe UI',sans-serif;
    color:#111827;
}

/* =====================================================
MAIN CONTAINER
===================================================== */

.block-container{
    padding-top:2rem;
    padding-left:3rem;
    padding-right:3rem;
    padding-bottom:2rem;
}

/* =====================================================
SIDEBAR
===================================================== */

section[data-testid="stSidebar"]{

    background:linear-gradient(180deg,#1f2937,#111827);

    width:320px !important;

    border-right:none;
}

/* =====================================================
SIDEBAR TEXT
===================================================== */

section[data-testid="stSidebar"] *{
    color:white !important;
}

/* =====================================================
LOGO
===================================================== */

.sidebar-logo{

    background:linear-gradient(135deg,#374151,#1f2937);

    padding:35px 20px;

    border-radius:30px;

    text-align:center;

    margin-top:15px;

    margin-bottom:35px;

    border:1px solid rgba(255,255,255,0.05);

    box-shadow:
    0 12px 30px rgba(0,0,0,0.25);
}

.sidebar-logo h1{

    font-size:44px;

    font-weight:900;

    color:white !important;

    margin-bottom:0;
}

.sidebar-logo h2{

    font-size:34px;

    font-weight:700;

    color:#93c5fd !important;
}

/* =====================================================
RADIO MENU
===================================================== */

.stRadio > div{
    gap:18px;
}

.stRadio > div label{

    background:#374151;

    border-radius:22px;

    padding:18px 22px;

    border:1px solid rgba(255,255,255,0.04);

    transition:0.3s;

    font-size:18px !important;

    font-weight:600;

    color:white !important;

    box-shadow:
    0 5px 20px rgba(0,0,0,0.15);
}

.stRadio > div label:hover{

    background:#4b5563;

    transform:translateX(5px);
}

/* =====================================================
TITLES
===================================================== */

.main-title{

    font-size:64px;

    font-weight:900;

    color:#111827;

    margin-bottom:25px;
}

.section-title{

    font-size:42px;

    font-weight:800;

    color:#111827;

    margin-top:25px;

    margin-bottom:25px;
}

/* =====================================================
WHITE CARDS
===================================================== */

.white-card,
.info-card,
.entity-box{

    background:white;

    border-radius:30px;

    padding:35px;

    border:1px solid #dbe3ec;

    box-shadow:
    0 10px 35px rgba(0,0,0,0.05);
}

/* =====================================================
INFO CARD
===================================================== */

.info-card{

    transition:0.3s;
}

.info-card:hover{

    transform:translateY(-4px);

    box-shadow:
    0 15px 35px rgba(0,0,0,0.08);
}

/* =====================================================
BEST RESULT BOX
===================================================== */

.green-box{

    background:linear-gradient(135deg,#2563eb,#3b82f6);

    border-radius:30px;

    padding:35px;

    color:white !important;

    font-size:28px;

    font-weight:700;

    box-shadow:
    0 12px 35px rgba(37,99,235,0.25);
}

/* =====================================================
REASON / QUESTIONS BOX
===================================================== */

.reason-box{

    background:#dbe4f0;

    border-radius:30px;

    padding:40px;

    color:#111827 !important;

   

    font-size:16px;
line-height:1.8;

    border:1px solid #cbd5e1;

    box-shadow:
    0 8px 25px rgba(0,0,0,0.05);
}

.reason-box h1,
.reason-box h2,
.reason-box h3,
.reason-box h4,
.reason-box p,
.reason-box b,
.reason-box span{

    color:#111827 !important;
}

/* =====================================================
SKILLS TAG
===================================================== */

.skill-tag{

    display:inline-block;

    background:#2563eb;

    color:white;

    padding:10px 22px;

    margin:8px;

    border-radius:40px;

    font-size:15px;

    font-weight:700;

    box-shadow:
    0 4px 12px rgba(37,99,235,0.25);
}

/* =====================================================
TEXT AREA
===================================================== */

textarea{

    background:white !important;

    color:#111827 !important;

    border-radius:24px !important;

    border:2px solid #cbd5e1 !important;

    font-size:18px !important;

    padding:18px !important;

    box-shadow:
    0 5px 18px rgba(0,0,0,0.04);
}

/* =====================================================
UPLOAD ZONE
===================================================== */

[data-testid="stFileUploader"]{

    background:white !important;

    border:2px dashed #9ca3af !important;

    border-radius:24px;

    padding:25px;

    box-shadow:
    0 6px 18px rgba(0,0,0,0.04);
}

[data-testid="stFileUploader"] section{

    background:transparent !important;

    border-radius:18px !important;

    padding:12px;
}

[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInput"] + div {
    background: transparent !important;
    color: #111827 !important;
}
/* =====================================================
BUTTONS
===================================================== */

.stButton > button{

    background:linear-gradient(135deg,#2563eb,#3b82f6);

    color:white;

    border:none;

    border-radius:18px;

    padding:16px 34px;

    font-size:19px;

    font-weight:700;

    transition:0.3s;

    box-shadow:
    0 10px 25px rgba(37,99,235,0.25);
}

.stButton > button:hover{

    transform:translateY(-3px);

    background:linear-gradient(135deg,#1d4ed8,#2563eb);
}

/* =====================================================
DATAFRAME
===================================================== */

[data-testid="stDataFrame"]{

    border-radius:24px;

    overflow:hidden;

    border:1px solid #dbe3ec;
}

/* =====================================================
TEXT COLORS
===================================================== */

h1,h2,h3,h4,h5,h6,p,li,label{
    color:#111827 !important;
}

/* =====================================================
SCROLLBAR
===================================================== */

::-webkit-scrollbar{
    width:10px;
}

::-webkit-scrollbar-thumb{
    background:#9ca3af;
    border-radius:20px;
}
/* =====================================================
UPLOAD TEXT FIX
===================================================== */

[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] div,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] p{

    color:#111827 !important;
}

/* =====================================================
UPLOAD BUTTON FIX
===================================================== */

[data-testid="stFileUploader"] button{

    background:linear-gradient(135deg,#2563eb,#3b82f6) !important;

    color:white !important;

    border:none !important;

    border-radius:14px !important;

    font-weight:700 !important;
}

/* =====================================================
INPUT TEXT FIX
===================================================== */

input{

    color:#111827 !important;
}

/* =====================================================
ENTITY TEXT FIX
===================================================== */

.entity-box p,
.entity-box span,
.entity-box div,
.entity-box li{

    color:#111827 !important;

    font-weight:500;
}

/* =====================================================
DOWNLOAD BUTTON FIX
===================================================== */

.stDownloadButton > button{

    background:linear-gradient(135deg,#2563eb,#3b82f6) !important;

    color:white !important;

    border:none !important;

    border-radius:18px !important;

    padding:15px 30px !important;

    font-size:18px !important;

    font-weight:700 !important;

    box-shadow:
    0 8px 25px rgba(37,99,235,0.25);
}

.stDownloadButton > button:hover{

    transform:translateY(-3px);

    background:linear-gradient(135deg,#1d4ed8,#2563eb) !important;
}

/* =====================================================
PLACEHOLDER FIX
===================================================== */

::placeholder{

    color:#475569 !important;

    opacity:1 !important;
}

/* =====================================================
EDUCATION / EMAIL / PHONE FIX
===================================================== */

.white-card,
.entity-box{

    color:#111827 !important;
}

.white-card p,
.entity-box p,
.white-card span,
.entity-box span{

    color:#111827 !important;
}
/* =====================================================
TEXT INSIDE WHITE BOXES
===================================================== */
mark {
    background: #93c5fd !important;
    color: #111827 !important;
    padding: 3px 6px;
    border-radius: 5px;
    font-weight: 600;
}
.white-card input,
.white-card textarea,
.white-card p,
.white-card span,
.white-card div,
.white-card label{

    color:#111827 !important;
}

/* =====================================================
ENTITY EXTRACTION TEXT
===================================================== */

.element-container p,
.element-container span,
.element-container div{

    color:#111827 !important;
}

/* =====================================================
STREAMLIT MARKDOWN TEXT
===================================================== */

.stMarkdown,
.stMarkdown p,
.stMarkdown span,
.stMarkdown div{

    color:#111827 !important;
}

/* =====================================================
INPUT PLACEHOLDER
===================================================== */

input::placeholder,
textarea::placeholder{

    color:#6b7280 !important;

    opacity:1 !important;
}            
</style>
""", unsafe_allow_html=True)



# =====================================================
# HOME PAGE
# =====================================================

if menu == "🏠 Home":

    st.markdown(
        '<div class="main-title">📄 AI Resume Analyzer & CV Ranking</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="white-card">

    <h2 style="
    font-size:42px;
    color:#0f172a;
    margin-bottom:30px;
    ">
    🚀 AI Features
    </h2>

    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">

        <h2>📄 CV Parsing</h2>

        <p>
        Extract candidate entities automatically using NLP.
        </p>

        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">

        <h2>🧠 NLP Ranking</h2>

        <p>
        Semantic similarity between resumes and job offers.
        </p>

        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">

        <h2>🎤 AI Questions</h2>

        <p>
        Generate interview questions using Gemini AI.
        </p>

        </div>
        """, unsafe_allow_html=True)

    st.markdown("""

    <hr style="
    margin-top:40px;
    margin-bottom:35px;
    border:1px solid #e2e8f0;
    ">

    <div style="
    font-size:22px;
    line-height:2.4;
    color:#0f172a;
    font-weight:600;
    ">

    ✅ Extract entities from CVs <br>
    ✅ Detect skills using NLP <br>
    ✅ Compare resumes with job offers <br>
    ✅ Rank multiple CVs automatically <br>
    ✅ Analyze candidate profiles <br>
    ✅ Generate AI interview questions <br>
    ✅ Support PDF, DOCX and Images <br>
    ✅ Automatic semantic candidate matching <br>

    </div>

    </div>

    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="white-card">

    <h2 style="
    font-size:38px;
    color:#0f172a;
    margin-bottom:25px;
    ">
    🚀 Project Description
    </h2>

    <p style="
    font-size:20px;
    line-height:2;
    color:#475569;
    ">

    This AI application analyzes resumes automatically using NLP and Semantic Similarity.

    <br><br>

    The system extracts:
    <br>
    • Candidate Name
    <br>
    • Skills
    <br>
    • Email
    <br>
    • Phone
    <br>
    • Education

    <br><br>

    Then compares all CVs with the job offer using Sentence Transformers.

    <br><br>

    Finally:
    <br>
    • ranks candidates
    <br>
    • generates interview questions
    <br>
    • explains matching reasons
    <br>
    • allows CV downloading

    </p>

    </div>
    """, unsafe_allow_html=True)
# =====================================================
# DATABASE
# =====================================================

DATABASE_FILE = "database.json"


def load_database():

    if os.path.exists(DATABASE_FILE):

        with open(DATABASE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    return []

def save_candidate(candidate):

    database = load_database()

    database.append(candidate)

    with open(DATABASE_FILE, "w", encoding="utf-8") as f:

        json.dump(database, f, indent=4, ensure_ascii=False)
# =====================================================
# MODEL
# =====================================================

model = SentenceTransformer('all-MiniLM-L6-v2')



# =====================================================
# PDF
# =====================================================

def extract_text_from_pdf(file):

    text = ""

    pdf = fitz.open(stream=file.read(), filetype="pdf")

    for page in pdf:
        text += page.get_text()

    return text

# =====================================================
# DOCX
# =====================================================

def extract_text_from_docx(file):

    doc = Document(file)

    text = ""

    for para in doc.paragraphs:
        text += para.text + "\n"

    return text

# =====================================================
# IMAGE OCR
# =====================================================

def extract_text_from_image(file):

    image = Image.open(file)

    text = pytesseract.image_to_string(image)

    return text

# =====================================================
# NAME EXTRACTION
# =====================================================

def extract_name(text):

    lines = text.split("\n")

    bad_words = [
        "profil","profile","formation","education",
        "experience","skills","project","projects",
        "contact","email","phone","master",
        "licence","university","curriculum",
        "vitae","compétence","competences",
        "gestion","communication","présentation",
        "developer","engineer","internship",
        "stage","manager","consultant",
        "java","python","react","node",
        "data","science","fullstack",
        "frontend","backend","devops",
        "scrum","cloud","aws",
    ]

    for line in lines[:20]:

        clean_line = line.strip()

        if not clean_line:
            continue

        # ignore emails
        if "@" in clean_line:
            continue

        # ignore numbers
        if re.search(r"\d", clean_line):
            continue

        # ignore long lines
        if len(clean_line.split()) > 4:
            continue

        # ignore very short
        if len(clean_line) < 5:
            continue

        # ignore bad words
        if any(word in clean_line.lower() for word in bad_words):
            continue

        # keep only names format
        words = clean_line.split()

        valid = True

        for word in words:

            if not word[0].isupper():
                valid = False

        if valid and 2 <= len(words) <= 3:

            return clean_line.title()

    return None
# =====================================================
# EMAIL
# =====================================================

def extract_email(text):

    match = re.findall(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,4}",
        text
    )

    if match:
        return match[0]

    return "Not Found"

# =====================================================
# PHONE
# =====================================================

def extract_phone(text):

    match = re.findall(
        r"\+?\d[\d -]{8,14}\d",
        text
    )

    if match:
        return match[0]

    return "Not Found"

# =====================================================
# EDUCATION
# =====================================================

def extract_education(text):

    education_keywords = [
        "master",
        "licence",
        "bachelor",
        "engineering",
        "doctorate",
        "phd",
        "university",
        "faculty",
        "school",
        "fst",
        "ensa",
        "est",
        "encg",
        "emi"
    ]

    bad_words = [
        "profile",
        "about",
        "experience",
        "project",
        "skills",
        "contact",
        "phone",
        "email",
        "publication",
        "certification"
    ]

    lines = text.split("\n")

    education = []

    for line in lines:

        clean_line = line.strip()

        if not clean_line:
            continue

        if len(clean_line.split()) < 3:
           continue

        # ignore long paragraphs
        if len(clean_line.split()) > 12:
            continue

        # ignore unwanted sections
        if any(word in clean_line.lower() for word in bad_words):
            continue

        # education detection
        for keyword in education_keywords:

            if keyword.lower() in clean_line.lower():

                if clean_line not in education:

                    education.append(clean_line)

    return ", ".join(education[:3])

# =====================================================
# SKILLS
# =====================================================
def extract_skills_from_text(text):

    skills_db = [
        "python","java","sql","html","css",
        "javascript","react","nodejs",
        "machine learning","deep learning",
        "NLP","tensorflow","pytorch",
        "power bi","excel","tableau","DL","ML","Flask",
        "c++","php","springboot","NOSQL","Generative AI",
        "mongodb","mysql","docker","Transformer Models",
        "linux","aws","git","langage c","javascript","Node.js","Streamlit"
    ]


    text_lower = text.lower()

    found_skills = []

    for skill in skills_db:

        if skill in text_lower:

            found_skills.append(skill)

    return found_skills
# =====================================================
# JOB OFFER
# =====================================================

# =====================================================
# CV RANKING MENU
# =====================================================

if menu == "📊 CV Ranking":

    st.markdown("""
    <div class="white-card">

    <h1 style="font-size:48px;">
    📊 Semantic CV Ranking
    </h1>

    <p style="font-size:20px;color:#475569;line-height:2;">

    Analyze resumes using AI semantic similarity and rank the best candidates automatically.

    </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📌 Job Offer</div>',
        unsafe_allow_html=True
    )

    job_description = st.text_area(
    "Enter Job Description",
    value=st.session_state.job_description,
    height=220
    )

    st.session_state.job_description = job_description

    job_file = st.file_uploader(
        "Upload Job Offer File",
        type=["pdf","docx"]
    )

    if job_file is not None:

        if job_file.name.endswith(".pdf"):

            job_description = extract_text_from_pdf(job_file)

        elif job_file.name.endswith(".docx"):

            job_description = extract_text_from_docx(job_file)

# uploaded_files = st.file_uploader(
#     "📂 Upload CVs",
#     type=["pdf","docx","png","jpg","jpeg"],
#     accept_multiple_files=True
# )
# =====================================================
# ANALYZE
# =====================================================

if menu == "📊 CV Ranking":

    if st.button("🚀 Analyze & Rank CVs"):

        results = []

        database = load_database()

        for candidate in database:

            text = candidate["CV Text"]

            name = candidate["Candidate Name"]

            email = candidate["Email"]

            phone = candidate["Phone"]

            education = candidate["Education"]

            skills = candidate["Skills"]



            # =========================
            # EMBEDDINGS
            # =========================

            cv_embedding = model.encode(
                text,
                convert_to_tensor=True
            )

            job_embedding = model.encode(
                job_description,
                convert_to_tensor=True
            )

            score = util.cos_sim(
                cv_embedding,
                job_embedding
            ).item() * 100

            # =========================
            # ENTITIES
            # =========================
            if score >= 75:
               level = "🔥 Excellent Match"

            elif score >= 55:
               level = "✅ Strong Match"

            elif score >= 35:
               level = "⚡ Average Match"

            else:
               level = "❌ Weak Match"

            results.append({

            "Candidate Name": name,
            "Level": level,

            "Similarity Score": round(score, 2),

            "Skills": ", ".join(skills),

            "Email": email,

            "Phone": phone,

            "Education": education
             })


        # =====================================================
        # SORT
        # =====================================================

        results = sorted(
            results,
            key=lambda x: x["Similarity Score"],
            reverse=True
        )
        

        st.session_state.results = results
        st.session_state.df = pd.DataFrame(results)

        if len(results) > 0:

            st.session_state.best_cv = results[0]

        best_cv = st.session_state.best_cv
        df = st.session_state.df
        results = st.session_state.results

        # =====================================================
        # BEST CV
        # =====================================================

        st.markdown(f"""
        <div class="green-box">

        ✅ BEST MATCHED CV: {best_cv['Candidate Name']}

        <br><br>

        🎯 Similarity Score: {best_cv['Similarity Score']}%

        </div>
        """, unsafe_allow_html=True)

            # =====================================================
            # TABLE
            # =====================================================

        st.markdown(
                '<div class="section-title">🏆 CV Ranking</div>',
                unsafe_allow_html=True
            )

        show_df = df.drop(
        columns=["Email","Phone"]
        )

        st.dataframe(show_df, use_container_width=True)

        # =====================================================
        # GEMINI WHY MATCHED
        # =====================================================

        st.markdown(
            '<div class="section-title">📌 Why This CV Matched</div>',
            unsafe_allow_html=True
        )

        why_prompt = f"""
        Tu es un expert RH en recrutement assisté par IA.

        Explique pourquoi ce candidat correspond à l'offre d'emploi.

        Nom du candidat:
        {best_cv['Candidate Name']}

        Compétences du candidat:
        {best_cv['Skills']}

        Formation du candidat:
        {best_cv['Education']}

        Score de similarité:
        {best_cv['Similarity Score']}

        Niveau de correspondance:
        {best_cv['Level']}

        Description du poste:
        {job_description}

        Exigences:

        - Rédige une analyse RH très détaillée
        - Rédige minimum 5 longs paragraphes
        - Explique en profondeur pourquoi le candidat correspond au poste
        - Analyse les compétences techniques une par une
        - Explique comment les compétences du candidat s'alignent avec l'offre
        - Analyse le parcours de formation
        - Explique les points forts du candidat
        - Explique le score de similarité sémantique en détail
        - Mentionne les technologies détectées dans le CV
        - Mentionne le potentiel et l'adaptabilité du candidat
        - Utilise un langage RH professionnel
        - Ajoute une recommandation finale d'embauche
        - Présente la réponse comme un rapport ATS d'entreprise
        - Utilise de petits titres de section professionnels
        - Garde un formatage propre et moderne
        - N'utilise PAS de balises HTML
        - N'utilise PAS de blocs de code markdown
        - Réponds UNIQUEMENT en français
        - Retourne uniquement du texte formaté
        """

        with st.spinner("Analyzing candidate matching..."):

            try:

                why_response = gemini_model.generate_content(why_prompt)
                clean_response = why_response.text

                # Remove ALL html tags completely
              
                clean_response = re.sub(r'<[^>]+>', '', clean_response)

                # Remove markdown symbols
                clean_response = clean_response.replace("```html", "")
                clean_response = clean_response.replace("```markdown", "")
                clean_response = clean_response.replace("```", "")
                clean_response = clean_response.replace("##", "")
                clean_response = clean_response.replace("###", "")
                clean_response = clean_response.replace("#", "")
                clean_response = clean_response.replace("**", "")

                # Convert newlines to <br> for display
                clean_response = clean_response.replace("\n", "<br>")

                st.markdown(f"""
                   <div class="reason-box">

                    {clean_response}

                    </div>
                """, unsafe_allow_html=True)

       

            except Exception as e:

                st.warning("Gemini explanation unavailable.")

if menu == "📄 Entity Extraction":

    st.markdown(
        '<div class="section-title">📄 CV Entity Extraction</div>',
        unsafe_allow_html=True
    )

    uploaded_cv = st.file_uploader(
        "Upload CV",
        type=["pdf","docx","png","jpg","jpeg"]
    )

    if uploaded_cv is None:
        if "extract_done" in st.session_state:
            del st.session_state["extract_done"]

    # =====================================================
    # LOAD SAVED CV FROM SESSION
    # =====================================================

    if uploaded_cv is not None:
        st.session_state.uploaded_cv_data = None

    if uploaded_cv is not None:

        col_btn1, col_btn2, col_btn3 = st.columns([1,1,1])
        with col_btn2:
            extract_btn = st.button("🔍 Extraire les Entités", use_container_width=True)

        if not extract_btn and "extract_done" not in st.session_state:
            st.stop()

        if extract_btn:
            st.session_state.extract_done = True

    if (uploaded_cv is not None and st.session_state.get("extract_done")) or (uploaded_cv is None and st.session_state.uploaded_cv_data is not None):

        # =====================================================
        # LOAD FROM SESSION
        # =====================================================

        if uploaded_cv is None:

            saved_data = st.session_state.uploaded_cv_data

            text = saved_data["text"]

            name = saved_data["name"]

            email = saved_data["email"]

            phone = saved_data["phone"]

            education = saved_data["education"]

            skills = saved_data["skills"]

            highlighted_text = saved_data["highlighted_text"]

        else:

            # =====================================================
            # TEXT EXTRACTION
            # =====================================================

            if uploaded_cv.name.endswith(".pdf"):

                text = extract_text_from_pdf(uploaded_cv)

            elif uploaded_cv.name.endswith(".docx"):

                text = extract_text_from_docx(uploaded_cv)

            else:

                text = extract_text_from_image(uploaded_cv)

            # =====================================================
            # ENTITIES
            # =====================================================

            name = extract_name(text)

            if not name:

                name = "Unknown Candidate"

            email = extract_email(text)

            phone = extract_phone(text)

            education = extract_education(text)

            skills = extract_skills_from_text(text)


            # =====================================================
            # SAVE TO DATABASE
            # ==================================================

            # =====================================================
            # SAVE SESSION
            # =====================================================

            # Clean RAW text before anything
            text = re.sub(r'<[^>]+>', '', text)
            text = text.replace("```", "")

            # Save CLEAN text to database
            candidate_data = {
                "Candidate Name": name,
                "Email": email,
                "Phone": phone,
                "Education": education,
                "Skills": skills,
                "CV Text": text
            }

            database = load_database()
            existing = False
            for candidate in database:
                if candidate["Candidate Name"] == name:
                    existing = True
            if not existing:
                save_candidate(candidate_data)

            # Highlight skills on clean text
            highlighted_text = text
            for skill in skills:
                pattern = r'(?<!\w)' + re.escape(skill) + r'(?!\w)'
                highlighted_text = re.sub(
                    pattern,
                    f"<mark style='background:#93c5fd;padding:3px 6px;border-radius:5px;color:#111827;font-weight:600;'>{skill}</mark>",
                    highlighted_text,
                    flags=re.IGNORECASE
                )    

            clean_highlighted_text = highlighted_text

            st.session_state.uploaded_cv_data = {

             "text": text,

             "name": name,

             "email": email,

             "phone": phone,

             "education": education,

             "skills": skills,

             "highlighted_text": clean_highlighted_text
            }

        # =====================================================
        # DISPLAY
        # =====================================================

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(f"""
            <div class="info-card">

            <h2>👤 {name}</h2>

            <p><b>Email:</b> {email}</p>

            <p><b>Phone:</b> {phone}</p>

            <p><b>Education:</b> {education}</p>

            </div>
            """, unsafe_allow_html=True)

        with col2:

            st.markdown("""
            <div class="info-card">

            <h2>📌 Skills</h2>

            </div>
            """, unsafe_allow_html=True)

            for skill in skills:

                st.markdown(
                    f"<span class='skill-tag'>{skill}</span>",
                    unsafe_allow_html=True
                )

        # =====================================================
        # HIGHLIGHTED TEXT
        # =====================================================

        st.markdown(
            '<div class="section-title">🧠 Highlighted CV Text</div>',
            unsafe_allow_html=True
        )

        safe_highlighted = re.sub(r'<(?!mark|/mark)[^>]+>', '', highlighted_text)
        st.markdown(f"""
        <div class="reason-box">

        {safe_highlighted}

        </div>
        """, unsafe_allow_html=True)

        st.success("✅ CV stored successfully in database")



if menu == "🎤 Interview Questions":
    if st.session_state.best_cv is None:

       st.warning("⚠ Please analyze CVs first from CV Ranking page.")

       st.stop()
    best_cv = st.session_state.best_cv
    df = st.session_state.df
    results = st.session_state.results

    if best_cv is not None:

        st.markdown("""
        ### 🎤 AI Interview Generator

        This module generates personalized interview questions automatically using Gemini AI.

        Generated questions:
        - Technical Questions
        - HR Questions
        - Project Questions
        - Internship Jury Questions
        """)
    # =====================================================
    # AI INTERVIEW QUESTIONS (GEMINI)
    # =====================================================

    st.markdown(
    '<div class="section-title">🎤 AI Interview Questions</div>',
    unsafe_allow_html=True
    )

    skills_text = best_cv["Skills"]

    prompt = f"""
    Tu es un expert en recrutement technique.

    Génère 10 questions d'entretien basées sur ce profil de candidat.

    Nom du candidat:
    {best_cv["Candidate Name"]}

    Compétences:
    {skills_text}

    Formation:
    {best_cv["Education"]}

    Description du poste:
    {st.session_state.job_description}

    Exigences:
    - Crée des questions techniques
    - Crée des questions sur les projets
    - Crée des questions RH
    - Questions adaptées à un jury de stage
    - Mentionne les technologies du candidat
    - Numérote chaque question
    - Ajoute une courte réponse attendue sous chaque question
    - Réponds UNIQUEMENT en français
    """

    with st.spinner("Generating AI Questions..."):

        try:

            response = gemini_model.generate_content(prompt)

            st.markdown(f"""
            <div class="reason-box">

            <h2>🤖 Personalized Questions for {best_cv['Candidate Name']}</h2>

            <br>

            {response.text.replace(chr(10),"<br>")}

            </div>
            """, unsafe_allow_html=True)

        except Exception as e:

            st.warning("Gemini API unavailable. Showing default interview questions.")

            default_questions = f"""

            1. Explain your experience with {skills_text}.

            2. What machine learning projects have you worked on?

            3. Why are you interested in this internship?

            4. Explain the difference between supervised and unsupervised learning.

            5. What libraries do you use in Python for Data Analysis?

            6. Describe a difficult technical problem you solved.

            7. How would you clean a noisy dataset?

            8. Explain overfitting in Machine Learning.

            9. What is your role in team projects?

            10. Why should we select you for this position?

            """

            st.markdown(f"""
            <div class="reason-box">

            <h2>🤖 Interview Questions for {best_cv['Candidate Name']}</h2>

            <br>

            {default_questions.replace(chr(10), "<br>")}

            </div>
            """, unsafe_allow_html=True)

            
    # =====================================================
    # DOWNLOAD BEST CV
    # =====================================================

    #st.markdown(
      #  '<div class="section-title">📥 Download Best CV</div>',
     #   unsafe_allow_html=True
    #)

    #file_bytes = best_cv["File"].getvalue()

    #st.download_button(
      #  label="⬇ Download Best Matched CV",
       # data=file_bytes,
       # file_name=best_cv["CV Name"],
        #mime="application/octet-stream"
   # )

    # =====================================================
    # DOWNLOAD JSON
    # =====================================================

    st.markdown(
        '<div class="section-title">📂 Download Results</div>',
        unsafe_allow_html=True
    )

    json_data = json.dumps(
        results,
        indent=4,
        default=str
    )

    st.download_button(
        label="⬇ Download JSON Results",
        data=json_data,
        file_name="results.json",
        mime="application/json"
    )