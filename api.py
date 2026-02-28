from fastapi import FastAPI
from pydantic import BaseModel

from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

app = FastAPI(title="Personal AI Agent")

# -------- LLM (LOCAL, LOW RAM) --------
llm = Ollama(model="phi3:mini")

# -------- Vector DB --------
db = Chroma(
    persist_directory="db",
    embedding_function=HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
)

retriever = db.as_retriever(search_kwargs={"k": 3})

# -------- Prompt --------
prompt = ChatPromptTemplate.from_template(
    """
You are a helpful AI assistant.
Answer ONLY using the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}
"""
)

# -------- Chain (NEW LANGCHAIN WAY) --------
chain = (
    {"context": retriever, "question": lambda x: x}
    | prompt
    | llm
    | StrOutputParser()
)

# -------- API Schema --------
class Question(BaseModel):
    question: str

# -------- API Endpoint --------
@app.post("/ask")
def ask(q: Question):
    answer = chain.invoke(q.question)
    return {"answer": answer}