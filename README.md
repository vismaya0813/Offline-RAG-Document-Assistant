## 🤖 Offline RAG Document Assistant for Technical Documentation Analysis
AI-powered document assistant built with Python, FastAPI, Redis, Jina Embeddings, and Mistral-7B for semantic search and contextual question answering using Retrieval-Augmented Generation (RAG).
## 🤖 Offline-RAG-Document-Assistant for Technical Documentation Analysis

An AI-powered document assistant that enables semantic search and contextual question answering over technical documentation using Retrieval-Augmented Generation (RAG).

The application combines modern embedding models, vector search, reranking, and Large Language Models (LLMs) to provide accurate and context-aware responses from technical documents.

---

## 📌 Overview

Traditional keyword-based search often fails to retrieve relevant information from large technical documentation.

This project addresses that challenge by implementing a Retrieval-Augmented Generation (RAG) pipeline that understands semantic meaning and generates accurate responses grounded in technical documents.

---
## 📌 Project Background

This project is an independent implementation of a Retrieval-Augmented Generation (RAG) based document assistant.

It demonstrates semantic document retrieval, vector search, neural reranking, and AI-powered question answering using publicly available models and open-source technologies.

No proprietary company code, confidential documents, or private datasets are included in this repository.

---

## ✨ Features

- 📄 Upload and process PDF documents
- 🔍 Semantic document search
- 🧠 Context-aware question answering
- ⚡ Fast vector similarity search
- 🤖 Mistral-7B powered responses
- 📚 Redis Vector Database
- 🎯 TinyBERT reranking
- 🌐 REST API using FastAPI

---

## 🏗️ System Architecture

```
User Query
      │
      ▼
FastAPI Backend
      │
      ▼
Jina Embeddings
      │
      ▼
Redis Vector Database
      │
      ▼
TinyBERT Re-ranker
      │
      ▼
Mistral-7B LLM
      │
      ▼
Generated Response
```
---

## 🛠️ Technology Stack

| Category | Technologies |
|-----------|--------------|
| Programming | Python |
| Backend | FastAPI |
| Vector Database | Redis + RediSearch |
| Embeddings | Jina Embeddings |
| Reranking | TinyBERT |
| LLM | Mistral-7B |
| Containerization | Docker |
| Version Control | Git & GitHub |

---

## 📂 Project Structure

```
Offline-RAG-Document-Assistant/
├── corebot/
│   ├── rag_bot.py
│   ├── data/
│   ├── .env.example
│   ├── .env.dev.example
│   ├── config_v1.json
│   ├── main.py
│   ├── core_bot.py
│   ├── data_model.py
│   ├── prompt.py
│   ├── redis_db.py
│   ├── reranker.py
│   ├── user_manager.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── database/
│   └── Redis database configuration
│
├── llm/
│   └── llama/
│       └── Local LLM integration
│
├── docker-compose.yml
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Getting Started

### Clone the repository

```bash
git clone https://github.com/vismaya0813/Offline-RAG-Document-Assistant.git

```

### Navigate to the project

```bash
cd Offline-RAG-Document-Assistant
```

### Install dependencies

```bash
pip install -r corebot/requirements.txt
```

### Start Redis

```bash
docker compose up
```

### Run the backend

```bash
uvicorn corebot.main:app --reload
```
---

## 📊 Key Capabilities

- Retrieval-Augmented Generation (RAG)
- Semantic Search
- PDF Document Processing
- Vector Similarity Search
- Technical Documentation Knowledge Base
- AI-powered Question Answering

---

## 🎯 Applications

- Technical Documentation Knowledge Base
- AI-powered Document Assistant
- Technical documentation search and support
- Networking and engineering document analysis
- Research Assistance

---

## 📈 Future Enhancements

- Multi-document collections
- OCR support
- Role-based authentication
- Multi-language support
- Voice interaction
- Cloud deployment

---

## 👨‍💻 Author

**Vismaya C**

M.Tech Computer Engineering

Python • AI • Network Automation • Backend Development

---

## 📄 License

This project is licensed under the MIT License.
