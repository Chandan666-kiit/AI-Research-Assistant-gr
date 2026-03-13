import os
import streamlit as st
import pdfplumber
from dotenv import load_dotenv
import arxiv
import wikipedia

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from pinecone import Pinecone

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

st.set_page_config(page_title="AI Research Assistant", layout="wide")

# -----------------------------
# Helper Functions
# -----------------------------

def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"
    return text


def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = splitter.create_documents([text])
    return docs


def search_arxiv(query):
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=2)

    docs = []
    for result in client.results(search):
        content = f"""
Title: {result.title}
Authors: {', '.join(a.name for a in result.authors)}
Abstract: {result.summary}
Link: {result.entry_id}
"""
        docs.append(Document(page_content=content))
    return docs


def search_wikipedia(query):
    docs = []
    try:
        titles = wikipedia.search(query, results=2)
        for title in titles:
            page = wikipedia.page(title)
            docs.append(Document(page_content=page.content[:2000]))
    except:
        pass
    return docs


# -----------------------------
# Pinecone Setup
# -----------------------------

def get_vectorstore(docs):

    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

    pc = Pinecone(api_key=PINECONE_API_KEY)

    index_name = "my-ai-index"

    if index_name not in [i.name for i in pc.list_indexes()]:
        pc.create_index(
            name=index_name,
            dimension=1536,
            metric="cosine"
        )

    vectorstore = PineconeVectorStore.from_documents(
        docs,
        embeddings,
        index_name=index_name
    )

    return vectorstore


# -----------------------------
# LLM Setup
# -----------------------------

def get_llm():
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.2
    )


# -----------------------------
# RAG Chain
# -----------------------------

def create_chain(vectorstore):

    retriever = vectorstore.as_retriever()

    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(
        """
You are a research assistant.

Use the following context to answer the question.

Context:
{context}

Question:
{input}

Answer:
"""
    )

    qa_chain = create_stuff_documents_chain(llm, prompt)

    chain = create_retrieval_chain(retriever, qa_chain)

    return chain


# -----------------------------
# Streamlit UI
# -----------------------------

st.title("🔍 AI Research Assistant")

mode = st.sidebar.radio(
    "Mode",
    ["Research Assistant", "Document Q&A"]
)

# -----------------------------
# Research Mode
# -----------------------------

if mode == "Research Assistant":

    query = st.text_input("Ask a research question")

    if st.button("Search") and query:

        with st.spinner("Searching sources..."):

            arxiv_docs = search_arxiv(query)
            wiki_docs = search_wikipedia(query)

            docs = arxiv_docs + wiki_docs

            embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

            vectorstore = PineconeVectorStore.from_documents(
                docs,
                embeddings,
                index_name="my-ai-index"
            )

            chain = create_chain(vectorstore)

            result = chain.invoke({"input": query})

            st.subheader("Answer")
            st.write(result["answer"])


# -----------------------------
# Document QA Mode
# -----------------------------

elif mode == "Document Q&A":

    uploaded_file = st.file_uploader("Upload PDF", type="pdf")

    if uploaded_file:

        with st.spinner("Processing document..."):

            text = extract_text_from_pdf(uploaded_file)

            docs = split_text(text)

            vectorstore = get_vectorstore(docs)

            chain = create_chain(vectorstore)

        st.success("Document ready!")

        question = st.text_input("Ask question about the document")

        if question:

            result = chain.invoke({"input": question})

            st.write(result["answer"])