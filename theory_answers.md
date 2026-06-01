# FAISS Theory Answers

## Q1: Difference between IndexFlatL2 and IndexFlatIP

* IndexFlatL2 uses Euclidean Distance (L2 distance) to measure similarity between vectors.
* IndexFlatIP uses Inner Product similarity.

Use Cases:

* Use IndexFlatL2 when working with distance-based similarity.
* Use IndexFlatIP when working with cosine similarity or maximum inner product search.

---

## Q2: Why normalize embeddings before using cosine similarity?

Cosine similarity depends only on the angle between vectors, not their magnitude.

By normalizing vectors:

* Every vector gets unit length.
* Inner product becomes equivalent to cosine similarity.
* Similarity comparisons become more accurate.

---

## Q3: What does Approximate Nearest Neighbour (ANN) mean?

Approximate Nearest Neighbour search finds vectors that are very close to the query vector without checking every single vector exactly.

Why acceptable:

* Much faster for large-scale datasets.
* Small trade-off in accuracy.
* Used in real-world systems like recommendation engines, semantic search, and RAG applications.
