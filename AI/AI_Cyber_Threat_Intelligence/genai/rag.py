"""
Phase 7: Hybrid Retrieval (Exact CVE Lookup + FAISS Semantic Search)

Why hybrid retrieval?
- If the user asks "Explain CVE-2024-1234", exact SQLite lookup guarantees
  that exact CVE is included in the retrieved evidence.
- For general questions like "Which exploited bugs affect Apache?",
  FAISS semantic search finds the most relevant records.
"""

import re

from langchain_community.vectorstores import FAISS

from genai.embeddings import (
    FAISS_INDEX_DIR,
    get_embedding_model,
    load_enriched_vulnerabilities,
    row_to_document,
)

CVE_PATTERN = re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE)


def load_faiss_index():
    """Load the saved local FAISS index from disk."""
    if not (FAISS_INDEX_DIR / "index.faiss").exists():
        print(f"FAISS index not found at: {FAISS_INDEX_DIR}")
        print("Run `python -m genai.embeddings` first.")
        return None

    embeddings = get_embedding_model()
    if embeddings is None:
        return None

    # Safe here because we created this local index file ourselves
    return FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def find_exact_cves_in_question(question):
    """Look up any exact CVE IDs mentioned in the user's question."""
    cve_ids = sorted({match.upper() for match in CVE_PATTERN.findall(question)})
    if not cve_ids:
        return []

    df = load_enriched_vulnerabilities()
    if df.empty:
        return []

    matched = df[df["cve_id"].isin(cve_ids)]
    return [row_to_document(row) for row in matched.to_dict(orient="records")]


def retrieve_relevant_docs(question, top_k=5):
    """
    Combine exact CVE lookup with FAISS semantic similarity search.
    Returns deduplicated LangChain Document objects.
    """
    docs = []
    seen_cves = set()

    # 1. Exact CVE matches first
    for doc in find_exact_cves_in_question(question):
        cve_id = doc.metadata.get("cve_id")
        if cve_id not in seen_cves:
            docs.append(doc)
            seen_cves.add(cve_id)

    # 2. Semantic search from FAISS
    vector_store = load_faiss_index()
    if vector_store is not None:
        similar_docs = vector_store.similarity_search(question, k=top_k)
        for doc in similar_docs:
            cve_id = doc.metadata.get("cve_id")
            if cve_id not in seen_cves:
                docs.append(doc)
                seen_cves.add(cve_id)

    return docs[:top_k]


def format_context_and_sources(docs):
    """Build the prompt evidence block and a clean list of source citations."""
    context_parts = []
    sources = []

    for index, doc in enumerate(docs, start=1):
        context_parts.append(f"[Evidence {index}]\n{doc.page_content}")
        sources.append({
            "cve_id": doc.metadata.get("cve_id", "UNKNOWN"),
            "source": doc.metadata.get("source", "NVD"),
            "reference_url": doc.metadata.get("reference_url", ""),
            "cvss_severity": doc.metadata.get("cvss_severity", "UNSCORED"),
            "is_known_exploited": doc.metadata.get("is_known_exploited", 0),
        })

    return "\n\n".join(context_parts), sources
