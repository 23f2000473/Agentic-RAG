from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from dataload import load_documents
from langchain_milvus import Milvus
from pymilvus import connections


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def sanitize_metadata(metadata: dict):
    return {
        k.replace(".", "_"): v
        for k, v in metadata.items()
    }




def preprocess_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    docs= splitter.split_documents(documents)

    for doc in docs:
        doc.metadata = sanitize_metadata(doc.metadata)
    return docs

documents= preprocess_documents(load_documents())


vectorstore = Milvus.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="milvus",
    connection_args={"host": "localhost", "port": "19530"},
    drop_old=True
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

