import os
import fitz
import spacy

# Load trained model
nlp = spacy.load("model/model-best")

# Dataset path
dataset_path = "datasets/data"

# Loop through folders
for folder in os.listdir(dataset_path):

    folder_path = os.path.join(dataset_path, folder)

    if os.path.isdir(folder_path):

        print(f"\n========== {folder} ==========\n")

        # Read first 2 PDFs فقط للتجربة
        pdf_files = os.listdir(folder_path)[:2]

        for file in pdf_files:

            if file.endswith(".pdf"):

                pdf_path = os.path.join(folder_path, file)

                try:
                    # Open PDF
                    doc_pdf = fitz.open(pdf_path)

                    text = ""

                    for page in doc_pdf:
                        text += page.get_text()

                    # NLP prediction
                    doc = nlp(text)

                    print(f"\n📄 CV: {file}\n")

                    # Show entities
                    for ent in doc.ents:
                        print(ent.text, "------>", ent.label_)

                except Exception as e:
                    print("Error:", e)