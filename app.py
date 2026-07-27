import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

st.set_page_config(page_title="AI PDF Chatbot")

st.title("📄 AI PDF Chatbot")
st.write("Ask questions about your PDF.")

# Load Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load FAISS Vector Store
db = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

# Load Ollama Model
llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

question = st.text_input("Enter your question:")

if st.button("Ask"):

    if question.strip() == "":
        st.warning("Please enter a question.")

    else:

        docs = db.similarity_search(question, k=3)

        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""
You are an AI assistant.

Answer ONLY from the given context.

If the answer is not present in the context, reply:

"I couldn't find that information in the PDF."

Context:
{context}

Question:
{question}

Answer:
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response.content)