"""
Φάση 2 - Βήμα 4: Σημασιολογική Αναζήτηση με FAISS
Αναζήτηση ερωτημάτων στο FAISS index και εξαγωγή αποτελεσμάτων σε TREC format.
"""

# IMPORTANT: torch must be imported FIRST to fix DLL loading order issue on Windows
import torch

import pandas as pd
import numpy as np
import json
from sentence_transformers import SentenceTransformer
import faiss

# Paths
QUERIES_FILE = "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/data/queries.csv"
INDEX_FILE = "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/data/faiss_index.bin"
DOC_IDS_FILE = "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/data/doc_ids.json"

# Output paths
OUTPUT_DIR = "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise"
RESULTS_TOP20 = f"{OUTPUT_DIR}/semantic_results_top20.txt"
RESULTS_TOP30 = f"{OUTPUT_DIR}/semantic_results_top30.txt"
RESULTS_TOP50 = f"{OUTPUT_DIR}/semantic_results_top50.txt"

# Model (same as used for documents)
MODEL_NAME = "all-MiniLM-L6-v2"

def load_resources():
    """Φόρτωση FAISS index, doc_ids και model."""
    
    print("Φόρτωση πόρων...")
    
    # Load FAISS index
    print(f"  - FAISS index: {INDEX_FILE}")
    index = faiss.read_index(INDEX_FILE)
    
    # Load doc_ids mapping
    print(f"  - Doc IDs: {DOC_IDS_FILE}")
    with open(DOC_IDS_FILE, "r", encoding="utf-8") as f:
        doc_ids = json.load(f)
    
    # Load model
    print(f"  - Model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    
    return index, doc_ids, model

def search_queries(index, doc_ids, model, queries_df, k_values=[20, 30, 50]):
    """
    Εκτέλεση ερωτημάτων στο FAISS index.
    Επιστρέφει αποτελέσματα για κάθε k value.
    """
    
    results = {k: [] for k in k_values}
    max_k = max(k_values)
    
    print(f"\nΕκτέλεση {len(queries_df)} ερωτημάτων...")
    
    for _, row in queries_df.iterrows():
        qid = row["ID"]
        query_text = row["Text"]
        
        print(f"Query {qid}: {query_text[:50]}...")
        
        # Encode query
        query_embedding = model.encode(
            [query_text], 
            normalize_embeddings=True
        ).astype('float32')
        
        # Search FAISS (get max_k results)
        scores, indices = index.search(query_embedding, max_k)
        
        # Store results for each k
        for k in k_values:
            for rank, (idx, score) in enumerate(zip(indices[0][:k], scores[0][:k]), start=1):
                doc_id = doc_ids[idx]
                results[k].append({
                    "qid": qid,
                    "doc_id": doc_id,
                    "rank": rank,
                    "score": float(score)
                })
    
    return results

def write_trec_results(results, output_file, run_name="SEMANTIC"):
    """
    Εγγραφή αποτελεσμάτων σε TREC format:
    query_id Q0 doc_id rank score run_name
    """
    
    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(f"{r['qid']} Q0 {r['doc_id']} {r['rank']} {r['score']:.6f} {run_name}\n")
    
    print(f"  → Αποθηκεύτηκε: {output_file}")

def main():
    # 1. Load resources
    index, doc_ids, model = load_resources()
    
    # 2. Load queries
    print(f"\nΦόρτωση ερωτημάτων από {QUERIES_FILE}...")
    queries_df = pd.read_csv(QUERIES_FILE)
    queries_df.columns = [c.strip() for c in queries_df.columns]
    print(f"Φορτώθηκαν {len(queries_df)} ερωτήματα.")
    
    # 3. Execute searches
    results = search_queries(index, doc_ids, model, queries_df)
    
    # 4. Write TREC results
    print("\nΑποθήκευση αποτελεσμάτων σε TREC format...")
    write_trec_results(results[20], RESULTS_TOP20)
    write_trec_results(results[30], RESULTS_TOP30)
    write_trec_results(results[50], RESULTS_TOP50)
    
    print("\n✓ Σημασιολογική αναζήτηση ολοκληρώθηκε!")

if __name__ == "__main__":
    main()
