import pandas as pd
from elasticsearch import Elasticsearch

INDEX_NAME = "ir2025_index"

# 1. Connect to Elasticsearch
es = Elasticsearch("http://localhost:9200")

# 2. Load queries (your CSV structure: ID, Text)
queries = pd.read_csv("C:/Users/vassi/OneDrive/Desktop/ergasia/data/queries.csv")

# 3. Output files for trec_eval
out20 = open("results_top20.txt", "w")
out30 = open("results_top30.txt", "w")
out50 = open("results_top50.txt", "w")

def write_results(output_file, qid, hits, k):
    """
    Write results in TREC format:
    query_id Q0 doc_id rank score run_name
    """
    for rank, hit in enumerate(hits[:k], start=1):
        doc_id = hit["_id"]
        score = hit["_score"]
        output_file.write(f"{qid} Q0 {doc_id} {rank} {score} BM25\n")

print("Executing queries...\n")

# 4. Loop through queries
for _, row in queries.iterrows():
    qid = row["ID"]           # σωστό για το queries.csv σου
    text = row["Text"]        # σωστό για το queries.csv σου
    
    print(f"Query {qid}: {text}")

    # Execute ES search (fetch top 50 once)
    response = es.search(
        index=INDEX_NAME,
        query={"match": {"text": text}},
        size=50
    )

    hits = response["hits"]["hits"]

    # Write trec formatted results
    write_results(out20, qid, hits, 20)
    write_results(out30, qid, hits, 30)
    write_results(out50, qid, hits, 50)

# 5. Close files
out20.close()
out30.close()
out50.close()

print("\n Created TREC result files:")
print("   → results_top20.txt")
print("   → results_top30.txt")
print("   → results_top50.txt")
