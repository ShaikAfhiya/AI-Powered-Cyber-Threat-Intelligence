"""
Phase 11: One-Command End-to-End Pipeline Runner

Runs the full AI Cyber Threat Intelligence workflow in order:
1. Phase 2: Collect live APIs -> clean -> merge -> SQLite
2. Phase 3: Exploratory Data Analysis (Plotly HTML reports)
3. Phase 4: Train ML model & save predictions to `ml_predictions`
4. Phase 5: NLP analysis of vulnerability descriptions
5. Phase 6: Isolation Forest anomaly detection
6. Phase 7: Build FAISS vector index (only if GEMINI_API_KEY is set)
7. Phase 8: Build NetworkX threat knowledge graph

Run from the project root folder:
    python run_all.py
"""

from analysis.eda import run_eda
from deep_learning.anomaly_detection import run_anomaly_detection
from deep_learning.nlp_analysis import run_nlp_analysis
from genai.embeddings import build_faiss_index
from graph.threat_graph import run_knowledge_graph
from machine_learning.predict import run_batch_predictions
from machine_learning.train_model import train_and_evaluate
from main import run_phase2_pipeline
from utils.config import get_env_key
from utils.logger import get_logger

logger = get_logger("run_all")


def run_full_pipeline():
    """Execute all offline/online project pipeline stages cleanly."""
    logger.info("Starting full AI Cyber Threat Intelligence pipeline...")

    print("\n>>> STEP 1/7: Live Data Collection & SQLite Storage")
    run_phase2_pipeline()

    print("\n>>> STEP 2/7: Exploratory Data Analysis")
    run_eda()

    print("\n>>> STEP 3/7: Machine Learning Training & Predictions")
    train_and_evaluate()
    run_batch_predictions()

    print("\n>>> STEP 4/7: NLP Description Analysis")
    run_nlp_analysis(use_transformer=False)

    print("\n>>> STEP 5/7: Anomaly Detection (Isolation Forest)")
    run_anomaly_detection()

    print("\n>>> STEP 6/7: FAISS Vector Index (RAG)")
    if get_env_key("GEMINI_API_KEY"):
        build_faiss_index()
    else:
        print("SKIPPED (FAISS): GEMINI_API_KEY is not set in .env yet.")

    print("\n>>> STEP 7/7: NetworkX Threat Knowledge Graph")
    run_knowledge_graph()

    logger.info("Full pipeline completed.")
    print("\n" + "=" * 70)
    print("ALL PIPELINE STEPS FINISHED!")
    print("Launch FastAPI  : uvicorn backend.routes:app --reload")
    print("Launch Dashboard: streamlit run frontend/dashboard.py")
    print("=" * 70)


if __name__ == "__main__":
    run_full_pipeline()
