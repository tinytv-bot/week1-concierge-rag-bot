import streamlit as st
import numpy as np
from google import genai

# --- 1. PAGE SETUP (The Webpage Header) ---
st.set_page_config(page_title="Concierge SOP Assistant", page_icon="🏢")
st.title("🏢 Operations & Concierge AI Assistant")
st.caption("Answers strictly from official building Standard Operating Procedures.")

# --- 2. SECURE API KEY SETUP ---
# Reads your secret key safely from Streamlit's encrypted vault (never hardcoded!)
if "GEMINI_API_KEY" not in st.secrets:
    st.error("⚠️ Missing GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# --- 3. LOAD & EMBED KNOWLEDGE BASE (Cached so it only runs ONCE!) ---
# @st.cache_resource tells Streamlit: "Save these vectors in memory so we don't recalculate on every click"
@st.cache_resource
def build_knowledge_base():
    with open("concierge_sop.txt", "r") as file:
        full_text = file.read()
    
    chunks = [s.strip() for s in full_text.split("\n\n") if s.strip()]
    
    embeddings = []
    for card in chunks:
        res = client.models.embed_content(
            model="gemini-embedding-001",
            contents=card
        )
        embeddings.append(res.embeddings[0].values)
        
    return chunks, np.array(embeddings)

sop_chunks, knowledge_vectors = build_knowledge_base()

# --- 4. CHAT HISTORY MEMORY ---
# Keeps previous messages visible on the webpage as the user chats
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! Ask me about elevator emergencies, fire alarms, lost key fobs, or noise complaints."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- 5. LIVE CHAT INPUT & RAG SEARCH ---
if user_question := st.chat_input("Type your question here (e.g., 'The lift is stuck!')..."):
    # Show user's message on screen
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    # Convert question to vector & find closest SOP card
    q_res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=user_question
    )
    q_vector = np.array(q_res.embeddings[0].values)
    scores = np.dot(knowledge_vectors, q_vector)
    best_idx = np.argmax(scores)
    retrieved_card = sop_chunks[best_idx]

    # Build strict prompt & get Gemini response
    strict_prompt = f"""
    You are a helpful residential concierge assistant.
    Answer the user's question using ONLY the official procedure provided below.
    If the answer is not in the procedure, reply strictly with: "I don't have that procedure in my manual. Please contact property management."
    
    OFFICIAL PROCEDURE:
    {retrieved_card}
    
    USER QUESTION:
    {user_question}
    """
    
    with st.chat_message("assistant"):
        with st.spinner("Checking SOP manual..."):
            answer = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=strict_prompt
            )
            st.markdown(answer.text)
            with st.expander("🔎 View Matched SOP Source"):
                st.caption(f"Similarity Score: {scores[best_idx]:.2f}")
                st.text(retrieved_card)

    st.session_state.messages.append({"role": "assistant", "content": answer.text})
