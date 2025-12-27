"""
Φάση 2 - Βήμα 2: Δημιουργία Embeddings με Sentence-Transformers
Χρησιμοποιεί το all-MiniLM-L6-v2 (384 dimensions) για γρήγορα και αποδοτικά embeddings.
"""

import json
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Paths
INPUT_FILE = "C:/Users/vassi/OneDrive/Desktop/ergasia/data/documents_semantic.jsonl"
EMBEDDINGS_FILE = "C:/Users/vassi/OneDrive/Desktop/ergasia/data/document_embeddings.npy"
DOC_IDS_FILE = "C:/Users/vassi/OneDrive/Desktop/ergasia/data/doc_ids.json"

# Model
MODEL_NAME = "all-MiniLM-L6-v2"  # 384 dimensions, πολύ γρήγορο
BATCH_SIZE = 64

def load_documents(filepath):
    """Φόρτωση εγγράφων από JSONL αρχείο."""
    documents = []
    doc_ids = []
    
    print(f"Φόρτωση εγγράφων από {filepath}...")
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            doc_ids.append(doc["doc_id"])
            documents.append(doc["text"])
    
    print(f"Φορτώθηκαν {len(documents)} έγγραφα.")
    return documents, doc_ids

def generate_embeddings(documents, model):
    """Δημιουργία embeddings για όλα τα έγγραφα."""
    print(f"\nΔημιουργία embeddings με {MODEL_NAME}...")
    print(f"Διάσταση embeddings: {model.get_sentence_embedding_dimension()}")
    
    # Encode in batches with progress bar
    embeddings = model.encode(
        documents,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True  # Κανονικοποίηση για cosine similarity
    )
    
    return embeddings

def main():
    # 1. Load documents
    documents, doc_ids = load_documents(INPUT_FILE)
    
    # 2. Load model
    print(f"\nΦόρτωση μοντέλου {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    
    # 3. Generate embeddings
    embeddings = generate_embeddings(documents, model)
    
    # 4. Save embeddings
    print(f"\nΑποθήκευση embeddings στο {EMBEDDINGS_FILE}...")
    np.save(EMBEDDINGS_FILE, embeddings)
    
    # 5. Save doc_ids mapping
    print(f"Αποθήκευση doc_ids στο {DOC_IDS_FILE}...")
    with open(DOC_IDS_FILE, "w", encoding="utf-8") as f:
        json.dump(doc_ids, f)
    
    print(f"\n✓ Ολοκληρώθηκε!")
    print(f"  Embeddings shape: {embeddings.shape}")
    print(f"  Αρχείο embeddings: {EMBEDDINGS_FILE}")
    print(f"  Αρχείο doc_ids: {DOC_IDS_FILE}")

if __name__ == "__main__":
    main()
