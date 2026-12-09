# 🌸 CHIT-CHATTER (RAG with Ollama)

Upload a PDF and chat with it privately using local AI. Nothing leaves your laptop.


## Tech Stack
- LangChain
- Ollama (LLM: `qwen2.5:3b`, Embeddings: `nomic-embed-text`)
- FAISS vector store
- Streamlit UI

## Setup
1. Install [Ollama](https://ollama.com) and pull the models:
   ```bash
   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run pdf_chatbot.py
   ```

## How it works
PDF → text chunks → embeddings → FAISS → top matching chunks → LLM answer with source pages.
