from typing import List, Tuple, Optional

import faiss
import numpy as np

# wrapper around embedding generation and FAISS index

def embed_texts(texts: List[str], openai_client=None, model: str = "text-embedding-ada-002") -> List[List[float]]:
    """Return embeddings for a list of texts using OpenAI API."""
    if openai_client is None:
        import openai
        openai_client = openai
    resp = openai_client.Embedding.create(input=texts, model=model)
    return [r['embedding'] for r in resp['data']]


def build_faiss_index(embeddings: List[List[float]]) -> faiss.IndexFlatL2:
    """Create a FAISS index from a list of vectors."""
    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    arr = np.array(embeddings).astype('float32')
    index.add(arr)
    return index


def search_index(index: faiss.IndexFlatL2, query_vec: List[float], top_k: int = 5) -> List[int]:
    """Return the indices of the top_k nearest neighbors."""
    q = np.array([query_vec]).astype('float32')
    distances, indices = index.search(q, top_k)
    return indices[0].tolist()



def answer_query(
    query: str,
    docs: List[str],
    openai_client=None,
    embed_model: str = "text-embedding-ada-002",
    llm_model: str = "gpt-4o-mini",
    top_k: int = 3,
):
    """Perform a simple RAG: find the most relevant docs and ask the LLM.

    Returns the LLM response string. ``docs`` should be the same texts used to
    build the embeddings/index.
    """
    if openai_client is None:
        import openai
        openai_client = openai
    # get embeddings for docs and query
    doc_embs = embed_texts(docs, openai_client=openai_client, model=embed_model)
    idx = build_faiss_index(doc_embs)
    q_emb = embed_texts([query], openai_client=openai_client, model=embed_model)[0]
    ids = search_index(idx, q_emb, top_k=top_k)
    context = "\n".join(docs[i] for i in ids)
    prompt = f"""
Use the following lecture excerpts as context:
{context}

Answer the question:
{query}
"""
    response = openai_client.ChatCompletion.create(
        model=llm_model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


if __name__ == "__main__":
    # simple demo (requires OpenAI key in env)
    docs = ["Neural networks are composed of layers.", "Backpropagation is how they learn."]
    embs = embed_texts(docs)
    idx = build_faiss_index(embs)
    q = embed_texts(["How do neural nets update weights?"])[0]
    print(search_index(idx, q))
