import spacy

# Load English model (download with: python -m spacy download en_core_web_sm)
nlp = spacy.load('en_core_web_sm')

sentence = "Kaustubh will go and play football with Karan and Faiz in the evening. He plays it very well with Messi."

doc = nlp(sentence)

print("Named Entities:\n")
for ent in doc.ents:
    print(ent.text, ent.start_char, ent.end_char, ent.label_)
