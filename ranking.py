from sentence_transformers import SentenceTransformer, util
import os
import fitz  # PyMuPDF

# download model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Job Offer
job_description = """
We are looking for a Data Scientist with experience in:
Python
Machine Learning
NLP
Deep Learning
SQL
"""

# dossier de CVs
CV_FOLDER = "cvs"

results = []

# lire tous les CVs
for file in os.listdir(CV_FOLDER):

    if file.endswith(".pdf"):

        path = os.path.join(CV_FOLDER, file)

        # extract the text from PDF
        doc = fitz.open(path)

        text = ""

        for page in doc:
            text += page.get_text()

        # embeddings
        emb1 = model.encode(job_description, convert_to_tensor=True)
        emb2 = model.encode(text, convert_to_tensor=True)

        # similarity
        score = util.pytorch_cos_sim(emb1, emb2).item()

        results.append((file, score))

# Organiser les resultats
results = sorted(results, key=lambda x: x[1], reverse=True)

# Show the results
print("\n===== CV Ranking =====\n")

for rank, (file, score) in enumerate(results, start=1):

    print(f"{rank}. {file}")
    print(f"Match Score: {score*100:.2f}%")
    print("-------------------")