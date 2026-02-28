import os
from dotenv import load_dotenv

#from langchain_community.chat_models import ChatOpenAI
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# LLM via OpenRouter
llm = llm = Ollama(model="phi3:mini")

# Vector DB
db = Chroma(
    persist_directory="db",
    embedding_function=HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
)

retriever = db.as_retriever()

prompt = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below.
    If the answer is not in the context, say "I don't know".

    Context:
    {context}

    Question:
    {question}
    """
)

chain = (
    {"context": retriever, "question": lambda x: x}
    | prompt
    | llm
    | StrOutputParser()
)

while True:
    q = input("Ask: ")
    if q.lower() in ["exit", "quit"]:
        break
    print("\nAI:", chain.invoke(q), "\n")