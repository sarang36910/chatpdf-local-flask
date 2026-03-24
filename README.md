📄 ChatPDF: Local Flask Application

ChatPDF Local is a web-based AI solution that enables users to upload PDF documents and interact with their content through natural language queries. By leveraging Llama 2 running locally, the application provides privacy-preserving document analysis and question-answering without relying on external cloud services or expensive API keys.

🌟 Key Differentiators

Local LLM Deployment: Complete data privacy—your documents never leave your machine.

Cost Effective: No API key dependencies, recurring subscription costs, or per-query charges.

RAG Architecture: Implements Retrieval-Augmented Generation for grounded and accurate responses.

Lightweight UI: A clean, intuitive Flask-based interface with drag-and-drop support.

🏗️ Technical Architecture

The application follows a modular three-tier architecture:

Frontend: HTML5, CSS3, and AJAX-based JavaScript for a responsive, real-time user experience.

Backend (Flask): Orchestrates text extraction, chunking, and the RAG pipeline using LangChain.

LLM Layer: Llama 2 (7B parameters) with 4-bit quantization for efficient inference on consumer hardware via llama-cpp-python.

The RAG Workflow

Ingestion: Extracts text from PDFs using PyPDF2.

Chunking: Splits text into 1000-character segments with 200-character overlap to maintain context.

Embeddings: Generates vectors using all-MiniLM-L6-v2 (Sentence-Transformers).

Vector Store: Uses FAISS for high-performance similarity searching.

Inference: Augments the user query with the top-k relevant document chunks to generate a context-aware answer.

🛠️ Technology Stack

Web Framework: Flask 2.x

LLM Orchestration: LangChain

PDF Processing: PyPDF2

Vector Database: FAISS

Model Format: GGUF (via llama-cpp-python)

🚀 Installation & Setup

Prerequisites

Python: 3.10 or 3.11

RAM: 8GB Minimum (16GB+ recommended)

Storage: ~15GB for model weights and environment

Steps

Clone the Repository

git clone [https://github.com/sarang36910/chatpdf-local-flask.git](https://github.com/sarang36910/chatpdf-local-flask.git)
cd chat_pdf



Create Virtual Environment

python -m venv chatpdf_env
source chatpdf_env/bin/activate  # On Windows: chatpdf_env\Scripts\activate



Install Dependencies

pip install -r requirements_llama.txt



Download Llama 2 Model

Download the llama-2-7b-chat.Q4_K_M.gguf (or similar) from Hugging Face.

Place it in the models/ directory.

Run the App

python app.py



Navigate to http://localhost:5000 in your browser.

🗺️ Roadmap

[ ] Phase 2 (Q1 2025): Multi-document simultaneous search & SQLite query history.

[ ] Phase 3 (Q2 2025): Multi-user authentication & Web-based model selector.

[ ] Phase 4 (Future): Real-time collaborative analysis & React Native mobile app.

👤 Author

Sarang P

Role: Data Scientist / Data Analyst

Portfolio: [Your Portfolio Link]

LinkedIn: [Your LinkedIn Link]

Document Version: 1.0 | Last Updated: December 25, 2025
