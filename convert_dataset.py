import json
import spacy
from spacy.tokens import DocBin

with open("dataset.json", "r", encoding="utf-8") as f:
    TRAIN_DATA = json.load(f)

nlp = spacy.blank("en")

def create_docbin(data, output_file):

    db = DocBin()

    for text, annot in data:

        doc = nlp.make_doc(text)

        ents = []

        for start, end, label in annot["entities"]:

            span = doc.char_span(
                start,
                end,
                label=label,
                alignment_mode="contract"
            )

            if span is not None:
                ents.append(span)

        doc.ents = ents

        db.add(doc)

    db.to_disk(output_file)

create_docbin(TRAIN_DATA, "train_data.spacy")

print("train_data.spacy created")