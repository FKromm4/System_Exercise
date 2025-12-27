from elasticsearch import Elasticsearch

# Connect using HTTP (security disabled)
es = Elasticsearch("http://localhost:9200")

INDEX_NAME = "ir2025_index"

# Check if index exists
if es.indices.exists(index=INDEX_NAME):
    print(f"Το index '{INDEX_NAME}' υπάρχει.")
else:
    print(f"Το index '{INDEX_NAME}' δεν βρέθηκε.")
    exit()

# Show index settings & mappings
print("\n--- Ρυθμίσεις & Mappings ---")
index_info = es.indices.get(index=INDEX_NAME)
print(index_info[INDEX_NAME])

# Document count
doc_count = es.count(index=INDEX_NAME)["count"]
print(f"\n📄 Συνολικά έγγραφα στο index: {doc_count}")

# Test search query
print("\n--- Δοκιμαστικό Query ---")
query_text = "european research council"  # example text

res = es.search(
    index=INDEX_NAME,
    query={"match": {"text": query_text}},
    size=5
)

if len(res["hits"]["hits"]) == 0:
    print("Δεν βρέθηκαν αποτελέσματα για το query.")
else:
    for hit in res["hits"]["hits"]:
        print(f"\nID: {hit['_id']}")
        print(f"Score: {hit['_score']}")
        print(f"Text snippet: {hit['_source']['text'][:200]}...")
