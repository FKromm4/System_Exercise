"""
Φάση 2 - Βήμα 1: Προεπεξεργασία κειμένων για Transformers
Ελαφριά προεπεξεργασία που διατηρεί τη σημασιολογία για sentence-transformers.
"""

import pandas as pd
import json
import re

def preprocess_for_transformers(input_path, output_path):
    """
    Προεπεξεργασία κειμένων IR2025 για sentence-transformers.
    Διατηρεί σημεία στίξης και κεφαλαία για καλύτερη σημασιολογική αναπαράσταση.
    """
    
    print(f"Διαβάζω: {input_path}")
    df = pd.read_csv(input_path, encoding="utf-8-sig")
    
    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]
    
    # Validate required columns
    if "id" not in df.columns:
        raise ValueError("Το CSV πρέπει να περιέχει στήλη 'id'.")
    if "text" not in df.columns:
        raise ValueError("Το CSV πρέπει να περιέχει στήλη 'text'.")
    
    df = df.rename(columns={"id": "doc_id"})
    
    def clean_text(text):
        """
        Ελαφριά προεπεξεργασία:
        - Αφαίρεση πολλαπλών κενών
        - Διατήρηση σημείων στίξης (σημαντικά για transformers)
        """
        text = str(text)
        text = re.sub(r'\s+', ' ', text).strip()  # Αφαίρεση πολλαπλών κενών
        return text
    
    df["text"] = df["text"].apply(clean_text)
    
    # Αφαίρεση κενών κειμένων
    df = df[df["text"].str.len() > 0]
    
    print(f"Παράδειγμα πρώτου εγγράφου:")
    print(f"  doc_id: {df.iloc[0]['doc_id']}")
    print(f"  text: {df.iloc[0]['text'][:200]}...")
    
    # Write JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            json.dump({"doc_id": str(row["doc_id"]), "text": row["text"]}, f)
            f.write("\n")
    
    print(f"\nΠροεπεξεργασία ολοκληρώθηκε.")
    print(f"Αποθηκεύτηκαν {len(df)} έγγραφα στο {output_path}")

if __name__ == "__main__":
    preprocess_for_transformers(
        "C:/Users/vassi/OneDrive/Desktop/ergasia/data/documents.csv",
        "C:/Users/vassi/OneDrive/Desktop/ergasia/data/documents_semantic.jsonl"
    )
