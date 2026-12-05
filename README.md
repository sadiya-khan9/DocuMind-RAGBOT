# Context-Aware Chatbot Using RAG

A conversational chatbot that remembers context and retrieves external information using Retrieval-Augmented Generation (RAG) with LangChain, ChromaDB, open-source BGE embeddings, and Google Gemini 2.5 Flash.

**Live demo:** https://ragbot-chat.streamlit.app/

## Features

- Context-aware conversations with chat history
- Document retrieval from a vectorized knowledge base
- Open-source BGE embeddings (`BAAI/bge-small-en-v1.5`) running locally on CPU, so there is no embedding API cost
- Support for PDF and TXT documents
- Streamlit chat interface

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Create a `.env` file** with your Google API key:
   ```
   GOOGLE_API_KEY=your_api_key_here
   ```
   Get your API key from [Google AI Studio](https://aistudio.google.com/).
   When deploying on Streamlit Community Cloud, add the same key in the app's Secrets settings instead of committing it.

3. **Add documents** to the `knowledge_base/` folder (PDF or TXT format).

4. **Run the app:**
   ```bash
   streamlit run app.py
   ```

5. Open your browser to the URL shown in the terminal (usually `http://localhost:8501`).

> **Note:** On the first run, the BGE embedding model is downloaded automatically from Hugging Face and cached. After that, embeddings are computed locally. Only answer generation calls the Gemini API.

## Project Structure

```
├── app.py                 # Streamlit UI
├── document_processor.py  # Document loading and chunking
├── vector_store.py        # ChromaDB vector store with BGE embeddings
├── rag_chain.py           # RAG chain with Gemini 2.5 Flash
├── knowledge_base/        # Your documents here
├── chroma_db/             # Auto-generated vector store
├── requirements.txt
└── .env
```

## How It Works

1. **Documents** are loaded and split into chunks
2. Chunks are converted to embeddings using the **BGE model** (run locally on CPU) and stored in **ChromaDB**
3. When you ask a question, the chatbot finds the most relevant chunks and sends them to **Gemini 2.5 Flash** along with your conversation history
4. Gemini generates an answer based on your documents