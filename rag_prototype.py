from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load corpus
with open("sample_corpus.txt", "r") as f:
    documents = [line.strip() for line in f.readlines() if line.strip()]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create embeddings
embeddings = model.encode(documents)

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# User query
query = "What is RAG?"

# Query embedding
query_embedding = model.encode([query])

# Retrieve top 2 documents
distances, indices = index.search(np.array(query_embedding), k=2)

retrieved_docs = [documents[i] for i in indices[0]]

# Build RAG prompt
context = "\n".join(retrieved_docs)

rag_prompt = f"""
Context:
{context}

Question:
{query}

Answer using the context above.
"""

print("RAG Prompt:")
print(rag_prompt)

# Simulated LLM response
response = """
RAG (Retrieval-Augmented Generation) combines information retrieval with language generation.
It retrieves relevant context and uses it to produce more accurate responses.
"""

print("\nLLM Response:")
print(response)
