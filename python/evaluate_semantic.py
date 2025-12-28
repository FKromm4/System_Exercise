"""
Φάση 2 - Βήμα 5: Αξιολόγηση με trec_eval
Αξιολογεί τα αποτελέσματα σημασιολογικής αναζήτησης και συγκρίνει με Φάση 1 (BM25).
"""

import subprocess
import os

# --- FILE PATHS ---
QRELS = "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/data/qrels.txt"

SEMANTIC_RESULTS = {
    "top20": "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/semantic_results_top20.txt",
    "top30": "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/semantic_results_top30.txt",
    "top50": "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/semantic_results_top50.txt"
}

BM25_RESULTS = {
    "top20": "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/results_top20.txt",
    "top30": "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/results_top30.txt",
    "top50": "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/results_top50.txt"
}

# trec_eval path
TREC_EVAL = "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise/trec_eval/trec_eval.exe"

OUTPUT_DIR = "C:/Users/vassi/OneDrive/Desktop/ergasia/System_Exercise"

def run_trec_eval(qrels, results, output_file):
    """Εκτέλεση trec_eval και αποθήκευση output."""
    cmd = [TREC_EVAL, qrels, results]
    with open(output_file, "w", encoding="utf-8") as f:
        subprocess.run(cmd, stdout=f, text=True)

def extract_metric(output_file, metric_name):
    """Εξαγωγή τιμής metric από το output αρχείο."""
    with open(output_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3 and parts[0] == metric_name:
                return float(parts[2])
    return None

def evaluate_run(results_file, tag, method):
    """Αξιολόγηση ενός run και επιστροφή metrics."""
    
    if not os.path.exists(results_file):
        print(f"  ⚠ Warning: {results_file} not found")
        return {"MAP": None, "P@5": None, "P@10": None, "P@15": None, "P@20": None}
    
    out_file = f"{OUTPUT_DIR}/trec_eval_{method}_{tag}.txt"
    
    run_trec_eval(QRELS, results_file, out_file)
    
    metrics = {
        "MAP": extract_metric(out_file, "map"),
        "P@5": extract_metric(out_file, "P_5"),
        "P@10": extract_metric(out_file, "P_10"),
        "P@15": extract_metric(out_file, "P_15"),
        "P@20": extract_metric(out_file, "P_20")
    }
    
    return metrics

def print_comparison_table(semantic_metrics, bm25_metrics):
    """Εκτύπωση πίνακα σύγκρισης."""
    
    print("\n" + "="*80)
    print("ΣΥΓΚΡΙΣΗ ΑΠΟΤΕΛΕΣΜΑΤΩΝ: Semantic (Transformers + FAISS) vs BM25 (Elasticsearch)")
    print("="*80)
    
    for k in ["top20", "top30", "top50"]:
        print(f"\n{'─'*80}")
        print(f"K = {k.upper()}")
        print(f"{'─'*80}")
        print(f"{'Metric':<10} {'Semantic':>12} {'BM25':>12} {'Διαφορά':>12} {'Καλύτερο':>12}")
        print(f"{'─'*80}")
        
        for metric in ["MAP", "P@5", "P@10", "P@15", "P@20"]:
            sem_val = semantic_metrics[k].get(metric, 0) or 0
            bm25_val = bm25_metrics[k].get(metric, 0) or 0
            diff = sem_val - bm25_val
            better = "Semantic" if diff > 0 else ("BM25" if diff < 0 else "Ισοπαλία")
            
            print(f"{metric:<10} {sem_val:>12.4f} {bm25_val:>12.4f} {diff:>+12.4f} {better:>12}")

def main():
    print("="*60)
    print("ΑΞΙΟΛΟΓΗΣΗ ΦΑΣΗΣ 2: Semantic Search (Transformers + FAISS)")
    print("="*60)
    
    semantic_metrics = {}
    bm25_metrics = {}
    
    # Evaluate Semantic results
    print("\n--- Αξιολόγηση Semantic Search ---")
    for tag, file in SEMANTIC_RESULTS.items():
        print(f"\nΑξιολόγηση {tag}...")
        semantic_metrics[tag] = evaluate_run(file, tag, "semantic")
        
        print(f"  MAP   = {semantic_metrics[tag]['MAP']}")
        print(f"  P@5   = {semantic_metrics[tag]['P@5']}")
        print(f"  P@10  = {semantic_metrics[tag]['P@10']}")
        print(f"  P@15  = {semantic_metrics[tag]['P@15']}")
        print(f"  P@20  = {semantic_metrics[tag]['P@20']}")
    
    # Evaluate BM25 results (Phase 1)
    print("\n--- Αξιολόγηση BM25 (Φάση 1) ---")
    for tag, file in BM25_RESULTS.items():
        print(f"\nΑξιολόγηση {tag}...")
        bm25_metrics[tag] = evaluate_run(file, tag, "bm25")
        
        print(f"  MAP   = {bm25_metrics[tag]['MAP']}")
        print(f"  P@5   = {bm25_metrics[tag]['P@5']}")
        print(f"  P@10  = {bm25_metrics[tag]['P@10']}")
        print(f"  P@15  = {bm25_metrics[tag]['P@15']}")
        print(f"  P@20  = {bm25_metrics[tag]['P@20']}")
    
    # Print comparison table
    print_comparison_table(semantic_metrics, bm25_metrics)
    
    print("\n✓ Αξιολόγηση ολοκληρώθηκε!")

if __name__ == "__main__":
    main()
