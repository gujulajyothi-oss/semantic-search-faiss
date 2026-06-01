from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -----------------------------------

# Knowledge Base Sentences

# -----------------------------------

documents = [
"How to reset your password using email verification.",
"Steps to update your billing information.",
"How to change your account username.",
"Troubleshooting login issues on mobile devices.",
"How to contact customer support for refunds.",
"Guide to enabling two-factor authentication.",
"How to cancel your subscription plan.",
"Instructions for updating profile settings.",
"How to recover a locked account.",
"Understanding payment failure errors."
]

# -----------------------------------

# Load Sentence Transformer Model

# -----------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------------

# Generate Embeddings

# -----------------------------------

embeddings = model.encode(documents)

# Convert embeddings to float32

embeddings = np.array(embeddings).astype("float32")

# Print embedding shape

print("Embedding Shape:", embeddings.shape)

# -----------------------------------

# Normalize Embeddings

# -----------------------------------

faiss.normalize_L2(embeddings)

# -----------------------------------

# Create FAISS Index

# -----------------------------------

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# Add embeddings to index

index.add(embeddings)

# Print total vectors

print("Total vectors in index:", index.ntotal)

# -----------------------------------

# Semantic Search Function

# -----------------------------------

def search(query, k=3):
    # Convert query into embedding
    query_embedding = model.encode([query])

    # Convert to float32
    query_embedding = np.array(query_embedding).astype("float32")

    # Normalize query embedding
    faiss.normalize_L2(query_embedding)

    # Search in FAISS index
    distances, indices = index.search(query_embedding, k)

    print("\nTop Matches:\n")

    for rank, idx in enumerate(indices[0]):
        print(f"Rank {rank + 1}")
        print(f"Score: {distances[0][rank]:.4f}")
        print(f"Matched Sentence: {documents[idx]}")
        print("-" * 50)

# -----------------------------------

# Test Queries

# -----------------------------------

test_queries = [
"I forgot my password",
"payment failed",
"cannot login to my account"
]

for query in test_queries:
    print("\nQuery:", query)
    search(query)

# -----------------------------------

# Interactive CLI Loop

# -----------------------------------

while True:
    user_query = input("\nEnter your query (type 'exit' to quit): ")

    if user_query.lower() == "exit":
        print("Exiting Semantic Search Engine...")
        break

    search(user_query)
