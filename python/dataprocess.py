import pandas as pd
import re
import json

def preprocess_documents(input_path, output_path):
    """
    Προεπεξεργασία κειμένων IR2025 για το ElasticSearch.
    Μετατρέπει CSV → JSONL, αφαιρεί ειδικούς χαρακτήρες, κάνει lowercase.
    """

    print(f"Διαβάζω: {input_path}")
    df = pd.read_csv(input_path, encoding="utf-8-sig")

    # normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    # rename id -> doc_id
    if "id" not in df.columns:
        raise ValueError("Το CSV πρέπει να περιέχει στήλη 'id'.")
    if "text" not in df.columns:
        raise ValueError("Το CSV πρέπει να περιέχει στήλη 'text'.")
    df = df.rename(columns={"id": "doc_id"})

    # basic text cleaning
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r"[^a-z\s]", " ", text)   # remove non-letters
        text = re.sub(r"\s+", " ", text).strip()
        return text

    df["text"] = df["text"].apply(clean_text)

    print("Παράδειγμα πρώτου εγγράφου:")
    print(df.iloc[0])

    # write JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            json.dump({"doc_id": row["doc_id"], "text": row["text"]}, f)
            f.write("\n")

    print(f"Προεπεξεργασία ολοκληρώθηκε. Αποθηκεύτηκαν {len(df)} έγγραφα στο {output_path}.")

if __name__ == "__main__":
    preprocess_documents("data/documents.csv", "data/documents_preprocessed.jsonl")
