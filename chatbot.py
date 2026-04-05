import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss

st.title("🤖 AI Healthcare Assistant")

documents = [
"Pneumonia is a lung infection causing cough and fever.",
"Treatment includes antibiotics and oxygen therapy.",
"Severe pneumonia cases require hospitalization.",
"Patients should monitor oxygen levels and breathing."
]

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(documents)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

def retrieve(query):

    q = model.encode([query])
    D,I = index.search(q,2)

    return [documents[i] for i in I[0]]

question = st.text_input("Ask a medical question")

if st.button("Ask AI Assistant"):

    answers = retrieve(question)

    for a in answers:
        st.info(a)