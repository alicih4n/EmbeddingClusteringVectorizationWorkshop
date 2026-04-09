# 📚 Embedding, Clustering & Vectorization Workshop

## 👥 Team Information

| Field | Details |
|---|---|
| **Team Name** | Group 3 |
| **Course** | Applied AI and Machine Learning (PROG8245) |
| **Assignment** | Embedding, Clustering & Vectorization Workshop |

### Team Members & Contribution

| # | Name | Student ID | Contribution |
|---|---|---|---|
| 1 | **Ali Cihan Ozdemir** | 9091405 | ✅ Fully completed the project independently (**100%**) |
| 2 | Roshan Bartaula | N/A | ❌ Did not contribute anything to the project (**0%**) |

> **Note:** Due to the non-participation of Member 2, Ali Cihan Ozdemir (Student ID: 9091405) completed all coding, documentation, and submission tasks independently.

---

## 📖 Project Overview

This Jupyter Notebook workshop covers foundational techniques in modern NLP and machine learning pipelines, progressing from simple text vectorization to advanced embedding models and their practical applications.

**Part 1** contains instructor-led demonstrations of:
- Word2Vec (Skip-gram & CBOW) on toy corpora
- A semantic chatbot for travel queries (bus schedule assistant)
- Brown Clustering with co-occurrence matrices
- GloVe background theory and pretrained vector loading
- Latent Semantic Analysis (LSA / TruncatedSVD)
- LangChain + OpenAI integration for travel assistant

**Part 2** (student implementation) adds a complete NLP pipeline on a real-world corpus:
- **Document Collection** – 5 Wikipedia articles on AI/ML topics
- **NLP Preprocessing Pipeline** – tokenization, normalization, stopword removal
- **Word2Vec (Predictive Model)** – Skip-gram and CBOW training + exploration
- **GloVe (Count-Based Model)** – trained from scratch using `glove-python-binary`
- **Comparison Table** – Word2Vec vs GloVe talking points in the context of the corpus

---

## 🗂️ Dataset Description

### Knowledge Corpus

The knowledge corpus used in **Part 2** was assembled programmatically using the [`wikipedia`](https://pypi.org/project/wikipedia/) Python library. It consists of the full text from five English Wikipedia articles. 

These specific articles were chosen to create a rich, domain-specific vocabulary with heavily overlapping terminology (e.g., *data, learning, neural, models, language*), making it an ideal dataset for training dense vector embeddings like Word2Vec and GloVe [1, 2].

| Article Topic | Description of Text Content | URL |
|---|---|---|
| **Machine learning** | Covers the study of statistical algorithms that learn from data and generalize to unseen data, performing tasks without explicit programming [3]. | [Link](https://en.wikipedia.org/wiki/Machine_learning) |
| **Natural language processing** | Details the subfield of AI concerned with the interaction between computers and human language, including text interpretation and generation [4, 5]. | [Link](https://en.wikipedia.org/wiki/Natural_language_processing) |
| **Deep learning** | Focuses on the utilization of multilayered artificial neural networks to perform tasks such as classification, regression, and representation learning[6, 7]. | [Link](https://en.wikipedia.org/wiki/Deep_learning) |
| **Artificial neural network** | Explains the biologically-inspired computational models organized in interconnected layers of "neurons" that process information and learn patterns [8, 9]. | [Link](https://en.wikipedia.org/wiki/Artificial_neural_network) |
| **Text mining** | Describes the process of deriving high-quality, structured information from unstructured text data using analytical methods [10, 11]. | [Link](https://en.wikipedia.org/wiki/Text_mining) |

*All Wikipedia content is available under the **[Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)** license.*

### Corpus Statistics (Approximate)

| Metric | Value |
|---|---|
| Number of source articles | 5 |
| Approximate total characters | ~230,000 |
| Approximate total sentences (after preprocessing) | ~1,500+ |
| Vocabulary size (min_count=3) | ~1,600+ unique tokens |

---

## 🗺️ Repository Structure

```text
EmbeddingClusteringVectorizationWorkshop/
├── EmbeddingClusteringVectorizationWorkshop.ipynb   ← Main notebook
├── README.md                                        ← This file
├── requirements.txt                                 ← Python dependencies
└── nltk_data/                                       ← Auto-created by notebook
    └── tokenizers/ & corpora/
```

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.9+
- pip

### Install Dependencies

```bash
pip install -r requirements.txt
pip install glove-python-binary   # Required for Part 2 (GloVe training)
```

### Key Libraries

| Library | Version | Purpose |
|---|---|---|
| gensim | 4.3.3 | Word2Vec training and loading |
| nltk | 3.9.1 | Tokenization and stopword removal |
| scikit-learn | 1.8.0 | TF-IDF, SVD/LSA, cosine similarity |
| numpy | 1.26.4 | Numerical operations |
| wikipedia | 1.4.0 | Wikipedia corpus collection |
| matplotlib | 3.10.3 | Visualization (dendrograms, plots) |
| scipy | 1.13.1 | Hierarchical clustering |
| glove-python-binary | latest | GloVe model training from scratch |

---

## 🚀 How to Run

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd EmbeddingClusteringVectorizationWorkshop
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   pip install glove-python-binary
   ```

3. **Launch Jupyter**
   ```bash
   jupyter notebook EmbeddingClusteringVectorizationWorkshop.ipynb
   ```

4. **Run all cells in order** (`Kernel` → `Restart & Run All`)

*Part 1 cells are pre-populated with outputs from the instructor demo. Part 2 cells fetch live Wikipedia content and train models fresh — expect ~2–5 minutes total runtime depending on your hardware.*

> **Note for the GloVe cell:** The notebook includes `!pip install glove-python-binary` automatically. If you encounter a C compiler issue on Windows, install Build Tools for Visual Studio first.

---

## 📚 Learning Objectives Covered

| Objective | Status |
|---|---|
| Understand text vectorization (BoW, TF-IDF) | ✅ Covered in Part 1 |
| Learn how Word2Vec embeddings capture semantic meaning | ✅ Parts 1 & 2 |
| Implement Word2Vec predictive model (Skip-gram + CBOW) | ✅ Part 2 |
| Implement GloVe count-based model from scratch | ✅ Part 2 |
| Apply NLP preprocessing pipeline to a real corpus | ✅ Part 2 |
| Explore vector space proximity for chatbot/retrieval | ✅ Part 1 |
| Compare Word2Vec vs GloVe with labeled talking points | ✅ Part 2 |
| Use Git/GitHub for version control and submission | ✅ Repo committed |

---

## 🗣️ Key Talking Points: Word2Vec vs GloVe

| Feature | Word2Vec | GloVe |
|---|---|---|
| **Learning paradigm** | Predictive (neural) | Count-based (matrix factorisation) |
| **Context scope** | Local window | Global co-occurrence matrix |
| **Rare word handling** | Strong (Skip-gram) | Weaker for very rare pairs |
| **Analogy reasoning** | Excellent | Good |
| **Pre-trained models** | Google News (3B tokens) | Stanford 6B / 840B tokens |
| **Best use on this corpus** | Semantic search, QA chatbot | Clustering, topic modelling |

---

## 📜 License

This project (student code, documentation, and notebooks) is submitted as academic coursework for PROG8245 — Applied AI and Machine Learning at Conestoga College. 

All Wikipedia-sourced text data is licensed under CC BY-SA 4.0. All other code is original work by Ali Cihan Ozdemir.