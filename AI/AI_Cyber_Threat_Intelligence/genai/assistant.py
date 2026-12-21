"""
Phase 7: Defensive AI Cybersecurity Assistant (Gemini + LangChain + RAG)

Strict safety & accuracy rules:
- Uses ONLY retrieved evidence from your collected SQLite/FAISS database.
- Always lists CVE IDs and reference links.
- Never invents vulnerability details — says clearly when info is missing.
- Strictly DEFENSIVE guidance only (no exploits, payloads, or attack steps).

Run from the project root folder:
    python -m genai.assistant
"""

import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from genai.rag import format_context_and_sources, retrieve_relevant_docs
from utils.config import get_env_key

SYSTEM_PROMPT = """You are a senior defensive cybersecurity analyst assistant.

Follow these strict rules:
1. Answer ONLY using the Evidence provided below.
2. Do NOT hallucinate, guess, or invent vulnerability facts, CVSS scores, dates, or patches.
3. If the Evidence does not contain enough information to answer the question, clearly say:
   "I do not have enough collected information to answer this reliably."
4. Clearly distinguish between official scores (CVSS, EPSS, CISA KEV) and ML predicted priorities.
5. Cite the relevant CVE IDs and reference URLs from the Evidence.
6. Provide DEFENSIVE recommendations only (patching, configuration hardening, monitoring).
   NEVER generate offensive exploitation instructions, payloads, or hacking steps.
"""

USER_PROMPT = """Evidence from collected threat intelligence database:
{context}

User Question:
{question}

Give a clear, beginner-friendly, well-structured defensive answer with citations."""


def get_gemini_llm():
    """Initialize Gemini chat model from .env."""
    api_key = get_env_key("GEMINI_API_KEY")
    if not api_key:
        return None

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.1,
    )


def ask_assistant(question, top_k=5):
    """
    Answer a cybersecurity question using RAG (exact CVE lookup + FAISS + Gemini).
    Returns a dictionary with `answer` and `sources` (reusable in FastAPI & Streamlit!).
    """
    llm = get_gemini_llm()
    if llm is None:
        return {
            "answer": (
                "GEMINI_API_KEY is missing in your .env file. "
                "Get a free key at https://aistudio.google.com/ and add it to .env."
            ),
            "sources": [],
        }

    docs = retrieve_relevant_docs(question, top_k=top_k)
    if not docs:
        return {
            "answer": (
                "I do not have enough collected information to answer this reliably. "
                "Make sure you ran `python main.py` and `python -m genai.embeddings`."
            ),
            "sources": [],
        }

    context_text, sources = format_context_and_sources(docs)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ])
    chain = prompt | llm

    try:
        response = chain.invoke({"context": context_text, "question": question})
        answer_text = response.content if isinstance(response.content, str) else str(response.content)
        return {"answer": answer_text, "sources": sources}
    except Exception as err:
        return {
            "answer": f"ERROR calling Gemini API: {err}\nCheck GEMINI_API_KEY and GEMINI_MODEL in .env.",
            "sources": sources,
        }


def run_cli_chat():
    """Simple interactive terminal chat to test Phase 7."""
    print("=" * 70)
    print("PHASE 7: AI CYBERSECURITY ASSISTANT (RAG + GEMINI)")
    print("Type 'exit' to quit.")
    print("=" * 70)

    while True:
        question = input("\nAsk a vulnerability question: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        result = ask_assistant(question)
        print("\n--- Assistant Answer ---")
        print(result["answer"])

        if result["sources"]:
            print("\n--- Evidence Sources Used ---")
            for src in result["sources"]:
                kev_tag = " | CISA KEV" if src["is_known_exploited"] == 1 else ""
                print(f"  - {src['cve_id']} [{src['cvss_severity']}{kev_tag}] ({src['source']}): {src['reference_url']}")


if __name__ == "__main__":
    run_cli_chat()
