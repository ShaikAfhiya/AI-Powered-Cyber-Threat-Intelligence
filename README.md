# 🛡️ Real-Time AI-Powered Cyber Threat Intelligence and Predictive Risk Analysis System

An AI-powered cybersecurity platform that collects live vulnerability and threat intelligence, analyses security risks, predicts vulnerability priorities using Machine Learning, detects unusual threat patterns, and provides evidence-based security insights through a Generative AI assistant.

---

## 📌 1. Project Overview

Cybersecurity vulnerabilities are discovered regularly, making it difficult for security teams to manually monitor, analyse, and prioritise every threat.

This project aims to simplify vulnerability management by combining **Live Threat Intelligence, Machine Learning, Natural Language Processing (NLP), Anomaly Detection, and Generative AI** into a unified platform.

The system collects vulnerability information from multiple cybersecurity sources, processes and stores the data, evaluates security risks, and provides actionable insights through an interactive dashboard and AI-powered assistant.

### 🎯 Main Objectives

- Collect real-time vulnerability and threat intelligence from multiple sources.
- Combine information from different cybersecurity databases.
- Analyse vulnerability severity and exploitation probability.
- Predict vulnerability priority using Machine Learning.
- Extract meaningful security information from vulnerability descriptions using NLP.
- Identify unusual threat patterns using Anomaly Detection.
- Provide evidence-based cybersecurity explanations using RAG.
- Display threat intelligence and risk analysis through an interactive dashboard.

---

## 🌐 2. Live Threat Intelligence Sources

The system integrates the following cybersecurity data sources:

| Data Source | Purpose |
|---|---|
| NVD (National Vulnerability Database) | Collect CVE IDs, descriptions, CVSS scores and affected products. |
| CISA KEV | Identify vulnerabilities known to be exploited in real-world attacks. |
| FIRST EPSS | Obtain estimated exploitation probabilities for vulnerabilities. |
| URLhaus | Collect malicious URL intelligence related to malware distribution. |

### Why combine multiple sources?

Each source provides different cybersecurity information. Combining them creates a more comprehensive view of vulnerabilities and potential threats.

---

## ⚙️ 3. Key Features

### 1. Live Threat Intelligence Collection

- Integrates with multiple cybersecurity APIs.
- Collects vulnerability and threat information.
- Supports incremental data updates.
- Handles duplicate records and missing information.
- Combines records using CVE IDs where applicable.

### 2. Data Preprocessing and Management

- Cleans and standardises collected data.
- Handles missing values.
- Removes duplicate records.
- Merges information from different sources.
- Performs feature engineering for Machine Learning.
- Stores processed information in SQLite.

### 3. Machine Learning – Vulnerability Priority Prediction

Uses a Random Forest classification model to predict vulnerability priority based on relevant features.

**Example features:**
- CVSS score
- EPSS score
- Attack vector
- Attack complexity
- Privileges required
- User interaction
- Known exploitation status

**Example priority categories:**
- Critical
- High
- Medium
- Low

The model is trained and evaluated using suitable labelled historical data. Predictions are intended to support security prioritisation, not replace security analysis.

### 4. NLP – Vulnerability Description Analysis

Uses Natural Language Processing to analyse technical vulnerability descriptions.

Extracts useful information such as:
- Attack type
- Vulnerability weakness
- Potential impact
- Attack vector
- Relevant security terminology

This helps convert technical vulnerability descriptions into structured, understandable information.

### 5. Anomaly Detection

Uses the Isolation Forest algorithm to identify unusual patterns in collected threat intelligence.

**Examples:**
- Sudden increases in newly reported vulnerabilities.
- Unusual concentrations of vulnerabilities affecting a vendor.
- Unexpected changes in high-EPSS vulnerability counts.
- Unusual increases in malicious URL observations.

Anomalies are treated as investigation signals rather than confirmed cyberattacks.

### 6. Generative AI – Cybersecurity Assistant

Integrates Gemini with LangChain and FAISS to develop a Retrieval-Augmented Generation (RAG) assistant.

The assistant can:
- Answer questions about collected vulnerabilities.
- Explain CVSS and EPSS scores.
- Compare vulnerability risk indicators.
- Explain ML priority predictions.
- Retrieve relevant vulnerability records.
- Provide defensive recommendations.
- Reference supporting evidence and source links.

The assistant uses retrieved information from the collected threat intelligence data to support its answers.

### 7. Interactive Security Dashboard

Provides a central interface for monitoring and analysing cybersecurity information.

**Dashboard features:**
- Total vulnerabilities collected.
- Critical, High, Medium and Low priority distribution.
- Highest EPSS vulnerabilities.
- Known Exploited Vulnerabilities.
- ML-based priority predictions.
- Anomaly detection results.
- Vendor-wise vulnerability analysis.
- AI-powered cybersecurity assistant.
- Interactive charts and visual reports.

---

## 🏗️ 4. System Architecture

```text
       LIVE THREAT INTELLIGENCE SOURCES
    ┌─────────┬──────────┬─────────┬──────────┐
    │   NVD   │ CISA KEV │  EPSS   │ URLhaus  │
    └────┬────┴─────┬────┴────┬────┴────┬─────┘
         └──────────┴─────────┴─────────┘
                         |
                         ▼
              DATA COLLECTION MODULE
                         |
                         ▼
             DATA PREPROCESSING MODULE
       Cleaning | Deduplication | Merging
                         |
                         ▼
                 SQLITE DATABASE
                         |
          ┌──────────────┼──────────────┐
          |              |              |
          ▼              ▼              ▼
     MACHINE           NLP          ANOMALY
     LEARNING        ANALYSIS       DETECTION
          |              |              |
          └──────────────┼──────────────┘
                         |
                         ▼
               GEMINI + RAG ASSISTANT
                 LangChain + FAISS
                         |
                         ▼
                  FASTAPI BACKEND
                         |
                         ▼
                STREAMLIT DASHBOARD
                         |
                         ▼
             SECURITY INSIGHTS & REPORTS
```

---

## 🛠️ 5. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| API Integration | Requests / HTTPX |
| Data Processing | Pandas, NumPy |
| Database | SQLite |
| Machine Learning | Scikit-learn, Random Forest |
| Anomaly Detection | Isolation Forest |
| NLP | Python NLP libraries |
| Generative AI | Google Gemini |
| RAG Framework | LangChain |
| Vector Database | FAISS |
| Backend | FastAPI |
| Frontend | Streamlit |
| Visualisation | Plotly |
| Version Control | Git, GitHub |

---

## 📁 6. Project Structure

```text
AI_Cyber_Threat_Intelligence/
│
├── main.py
├── requirements.txt
├── .env
├── README.md
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── database/
│
├── collectors/
│   ├── nvd_collector.py
│   ├── cisa_collector.py
│   ├── epss_collector.py
│   └── urlhaus_collector.py
│
├── preprocessing/
│   ├── clean_data.py
│   ├── feature_engineering.py
│   └── merge_data.py
│
├── database/
│   └── db.py
│
├── machine_learning/
│   ├── train_model.py
│   ├── predict.py
│   ├── evaluate_model.py
│   └── model.pkl
│
├── nlp/
│   └── description_analysis.py
│
├── anomaly_detection/
│   └── detect_anomalies.py
│
├── genai/
│   ├── embeddings.py
│   ├── rag.py
│   └── assistant.py
│
├── backend/
│   └── routes.py
│
├── frontend/
│   └── dashboard.py
│
└── utils/
    ├── config.py
    ├── logger.py
    └── database.py
```

*The structure represents the planned organisation of the project. Individual files and modules should be included as they are implemented.*

---

## 🚀 7. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/ShaikAfhiya/AI-Powered-Cyber-Threat-Intelligence
cd AI_Cyber_Threat_Intelligence
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root.

```env
NVD_API_KEY=your_nvd_api_key
URLHAUS_AUTH_KEY=your_urlhaus_auth_key
GEMINI_API_KEY=your_gemini_api_key
```

Obtain credentials from the respective providers where required.

**Important:** Never upload `.env` or expose API keys in GitHub.

Add the following to `.gitignore`:

```text
.env
venv/
__pycache__/
*.pyc
```

### Step 5: Run the Application

The exact commands depend on the implemented entry points.

Example:

Start the FastAPI backend:

```bash
uvicorn backend.routes:app --reload
```

Start the Streamlit dashboard:

```bash
streamlit run frontend/dashboard.py
```

---

## 📊 8. Example System Output

Example vulnerability analysis:

| Attribute | Example Result |
|---|---|
| CVE ID | CVE-2026-151097 |
| CVSS Score | 8.8 |
| CVSS Severity | High |
| EPSS Score | 0.00615 |
| Known Exploited | No / Not listed in KEV |
| ML Predicted Priority | High |
| Model Confidence | 65.37% |

*Illustrative example based on a development test record. Verify current source data before treating it as an official vulnerability assessment.*

### Example AI Assistant Questions

- Which vulnerabilities have the highest EPSS scores?
- Explain a particular CVE in simple language.
- Which vulnerabilities are listed in CISA KEV?
- Why did the ML model classify this vulnerability as High?
- Compare CVSS and EPSS scores.
- Identify unusual vulnerability trends.
- What defensive actions should be considered for a particular vulnerability?

---

## 🔒 9. Security and Reliability Considerations

- Use official data sources wherever possible.
- Handle API failures, rate limits and missing data.
- Maintain source references and collection timestamps.
- Avoid duplicate vulnerability records.
- Validate and evaluate ML predictions.
- Do not interpret ML confidence as exploitation probability.
- Do not treat anomalies as confirmed attacks.
- Use evidence-based AI responses.
- Keep API keys and credentials secure.
- Apply defensive security practices when presenting recommendations.

---

## 🔮 10. Future Enhancements

- Advanced vulnerability relationship visualisation using NetworkX.
- Improved threat correlation across vendors and products.
- More comprehensive historical trend analysis.
- Model explainability using feature importance and SHAP.
- Automated vulnerability report generation.
- Additional threat intelligence integrations.
- Improved retrieval and source-grounded AI explanations.
- Deployment with scheduled data collection and monitoring.

---

## 🎯 11. Project Outcome

The proposed system combines live cybersecurity intelligence, Machine Learning, NLP, anomaly detection and Generative AI to support vulnerability analysis and risk-based prioritisation.

It aims to reduce manual analysis effort, improve visibility into emerging vulnerabilities, and provide security teams with useful information for making informed defensive decisions.

---

## 👩‍💻 Author

**Shaik Afhiya**

AI / ML Enthusiast | Python | Machine Learning | Generative AI | RAG

---

⭐ If you find this project useful, consider giving the repository a star!
