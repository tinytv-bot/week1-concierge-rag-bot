# week1-concierge-rag-bot

# 🏢 Operations & Concierge RAG Assistant (Week 1 AI Sprint)

### 🔗 [Try the Live Web App Here](https://week1-concierge-rag-bot.streamlit.app/)

### 🎯 What It Does
A Python-based Retrieval-Augmented Generation (RAG) assistant that answers residential building and emergency questions strictly from official Standard Operating Procedures (SOPs)—eliminating AI hallucinations.

### 🧠 How It Works Under the Hood
1. **Chunking:** Splits raw SOP manuals into isolated procedure cards so context stays focused.
2. **Vector Embeddings (`gemini-embedding-001`):** Converts each procedure into 3,072-dimensional numerical coordinates based on semantic meaning rather than exact keywords.
3. **Semantic Retrieval (`NumPy`):** Calculates dot-product similarity between a user's question and stored vectors—successfully matching synonyms (e.g., *"lift"* ➔ *"Elevator Malfunction"*).
4. **Grounded Generation (`gemini-3.5-flash-lite`):** Injects only the top-matching procedure into a strict system prompt, instructing the model to decline out-of-scope questions (e.g., unknown Wi-Fi passwords).

### 🧪 Key Test Results
* **Synonym Query:** *"The lift stopped moving between floors"* ➔ Correctly retrieved the Elevator Entrapment SOP and provided dispatch steps.
* **Out-of-Scope Query:** *"What is the lobby Wi-Fi password?"* ➔ Safely refused to guess and directed the user to property management.

### 🚀 How to Run
1. Open `week1_concierge_rag_bot.ipynb` in Google Colab.
2. Upload `concierge_sop.txt` to the Colab session files.
3. Add your free Gemini API key in Block 1 and run all cells.
