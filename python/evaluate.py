import subprocess

# --- FILE PATHS ---
QRELS = "C:/Users/vassi/OneDrive/Desktop/ergasia/data/qrels.txt"

RESULTS_FILES = {
    "top20": "results_top20.txt",
    "top30": "results_top30.txt",
    "top50": "results_top50.txt"
}

# ΠΛΗΡΕΣ PATH ΤΟΥ trec_eval.exe
TREC = "C:/Users/vassi/OneDrive/Desktop/ergasia/trec_eval/trec_eval.exe"

def run_trec_eval(qrels, results, output_file):
    """
    Εκτελεί trec_eval και γράφει το πλήρες output σε αρχείο.
    """
    cmd = [TREC, qrels, results]   # <-- ΧΡΗΣΙΜΟΠΟΙΕΙ ΤΟ ΠΛΗΡΕΣ PATH
    with open(output_file, "w", encoding="utf-8") as f:
        subprocess.run(cmd, stdout=f, text=True)

def extract_metric(output_file, metric_name):
    """
    Διαβάζει το αρχείο εξόδου και επιστρέφει την τιμή του ζητούμενου metric.
    """
    with open(output_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3 and parts[0] == metric_name:
                return float(parts[2])
    return None


print("\nRunning evaluation with trec_eval...\n")

for tag, file in RESULTS_FILES.items():

    out_file = f"trec_eval_output_{tag}.txt"

    print(f"Evaluating {file} ...")

    # 1. Run trec_eval
    run_trec_eval(QRELS, file, out_file)
    print(f"Full trec_eval output saved: {out_file}")

    # 2. Extract required metrics
    map_score  = extract_metric(out_file, "map")
    p5         = extract_metric(out_file, "P_5")
    p10        = extract_metric(out_file, "P_10")
    p15        = extract_metric(out_file, "P_15")
    p20        = extract_metric(out_file, "P_20")

    print(f"\nResults for {tag.upper()}:")
    print(f"   MAP       = {map_score}")
    print(f"   P@5       = {p5}")
    print(f"   P@10      = {p10}")
    print(f"   P@15      = {p15}")
    print(f"   P@20      = {p20}")
    print("\n" + "-"*50)

print("\nEvaluation finished.")
