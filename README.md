# AI PDF Chatbot with RAG

This project is an AI-powered chatbot that answers questions from a PDF document using Retrieval-Augmented Generation (RAG).

## Features

- Upload PDF
- Split PDF into text chunks
- Generate embeddings using HuggingFace
- Store embeddings in FAISS
- Retrieve relevant information
- Answer questions using Gemini/Ollama
- Streamlit Web Interface

## Technologies

- Python
- Streamlit
- LangChain
- HuggingFace
- FAISS
- Google Gemini API
- Ollama

## Installation

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GOOGLE_API_KEY=YOUR_API_KEY
```

Generate vector database:

```bash
python ingest.py
```

Run the application:

```bash
streamlit run app.py
```

## Project Structure

```
AI-Chatbot/
│── app.py
│── ingest.py
│── requirements.txt
│── README.md
│── .gitignore
│── data/
│   └── sample.pdf
│── vectorstore/
│   ├── index.faiss
│   └── index.pkl
```