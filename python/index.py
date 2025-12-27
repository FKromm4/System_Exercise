from elasticsearch import Elasticsearch, helpers
import json

# Instantiate Elasticsearch client (όπως στο example)
client = Elasticsearch("http://localhost:9200")

INDEX_NAME = "ir2025_index"

# Delete old index
try:
    client.indices.delete(index=INDEX_NAME)
    print("Old index deleted.")
except:
    print("No previous index found.")

# Create mapping
mapping = {
    "settings": {
        "analysis": {
            "analyzer": {
                "english_custom": {
                    "type": "standard",
                    "stopwords": "_english_"
                }
            }
        },
        "similarity": {
            "bm25_custom": {
                "type": "BM25",
                "k1": 1.2,
                "b": 0.75
            }
        }
    },
    "mappings": {
        "properties": {
            "doc_id": {"type": "keyword"},
            "text": {
                "type": "text",
                "analyzer": "english_custom",
                "similarity": "bm25_custom"
            }
        }
    }
}

# Create index
client.indices.create(index=INDEX_NAME, body=mapping)
print(f"Index '{INDEX_NAME}' created.")

# Bulk indexing
docs = []
input_file = "C:/Users/vassi/OneDrive/Desktop/ergasia/data/documents_preprocessed.jsonl"

with open(input_file, "r", encoding="utf-8") as file:
    for line in file:
        doc = json.loads(line)
        docs.append({
            "_index": INDEX_NAME,
            "_id": doc["doc_id"],
            "_source": doc
        })

helpers.bulk(client, docs)
print(f"Indexed {len(docs)} documents into '{INDEX_NAME}'")
