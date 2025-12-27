"""
Φάση 2 - Βήμα 3: Δημιουργία FAISS Index
Δημιουργεί ευρετήριο FAISS IndexFlatIP για γρήγορη αναζήτηση με cosine similarity.
"""

import numpy as np
import faiss

# Paths
EMBEDDINGS_FILE = "C:/Users/vassi/OneDrive/Desktop/ergasia/data/document_embeddings.npy"
INDEX_FILE = "C:/Users/vassi/OneDrive/Desktop/ergasia/data/faiss_index.bin"

def build_faiss_index():
    """
    Δημιουργία FAISS index από τα embeddings.
    Χρησιμοποιεί IndexFlatIP (Inner Product) για cosine similarity
    (τα embeddings είναι ήδη κανονικοποιημένα).
    """
    
    # 1. Load embeddings
    print(f"Φόρτωση embeddings από {EMBEDDINGS_FILE}...")
    embeddings = np.load(EMBEDDINGS_FILE)
    
    print(f"Embeddings shape: {embeddings.shape}")
    n_docs, dim = embeddings.shape
    
    # 2. Ensure float32 (required by FAISS)
    embeddings = embeddings.astype('float32')
    
    # 3. Create FAISS index
    # IndexFlatIP = Inner Product (cosine similarity για κανονικοποιημένα vectors)
    print(f"\nΔημιουργία FAISS IndexFlatIP (dimension={dim})...")
    index = faiss.IndexFlatIP(dim)
    
    # 4. Add vectors to index
    print(f"Προσθήκη {n_docs} διανυσμάτων στο ευρετήριο...")
    index.add(embeddings)
    
    print(f"Συνολικά vectors στο index: {index.ntotal}")
    
    # 5. Save index
    print(f"\nΑποθήκευση index στο {INDEX_FILE}...")
    faiss.write_index(index, INDEX_FILE)
    
    print(f"\n✓ FAISS index δημιουργήθηκε επιτυχώς!")
    print(f"  Αρχείο: {INDEX_FILE}")
    print(f"  Τύπος: IndexFlatIP (Inner Product / Cosine Similarity)")
    print(f"  Διάσταση: {dim}")
    print(f"  Έγγραφα: {n_docs}")

if __name__ == "__main__":
    build_faiss_index()
