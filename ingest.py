import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

documents = []

for file in os.listdir("data"):
    path = f"data/{file}"
    if file.endswith(".txt"):
        documents.extend(TextLoader(path).load())
    elif file.endswith(".pdf"):
        documents.extend(PyPDFLoader(path).load())

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma.from_documents(
    docs,
    embeddings,
    persist_directory="db"
)

db.persist()
print("✅ Documents indexed successfully")