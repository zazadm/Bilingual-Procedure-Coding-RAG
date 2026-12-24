Bilingual Dual-Knowledge RAG medical procedure coding system

## Repository Structure

```text
Bilingual-Procedure-Coding-RAG/
├── notebooks/
│   ├── 01_Data_Exploration.ipynb
│   ├── 02_Final_Document_Quality_Check.ipynb
│   ├── 03_Embedding_Text_Generation.ipynb
│   ├── 04_RAG_Context_and_Retrieval.ipynb
│   ├── 05_RAG_Generation_and_Final_Coding.ipynb
│   ├── 06_RAG_Evaluation.ipynb
│   ├── 07_Interactive_RAG_Demo.ipynb
│   ├── 08_Standalone_RAG_System.ipynb
│   ├── 09_Precision_Recall_F1_Analysis.ipynb
│   └── 10_Ablation_Study.ipynb
├── src/
│   ├── __init__.py
│   └── rag_engine.py
├── data/
│   ├── processed/
│   │   └── sample_dataset.xlsx
│   ├── evaluation/
│   ├── generation/
│   └── ablation/
│       ├── evaluation/
│       └── generation/
├── multilingual_evaluation/
│   ├── 01_Historical_Baseline_and_Configuration_Validation.ipynb
│   ├── 02_Persian_Query_Embedding_and_Retrieval.ipynb
│   ├── 03_Persian_Code_Generation.ipynb
│   ├── 04_Persian_English_Coding_Evaluation.ipynb
│   └── outputs/
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

## Sample Dataset

A 10-record sample dataset containing the original 34-column structure is provided in:

`data/processed/sample_dataset.xlsx`

The sample includes English and Persian medical procedure phrases, medical specialties, reference codes, classification components, and associated contextual information.