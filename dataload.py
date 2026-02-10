import os
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader,
    UnstructuredExcelLoader
)



def load_documents(data_dir="data"):
    docs = []

    for filename in os.listdir(data_dir):
        filepath = os.path.join(data_dir, filename)

        if filename.lower().endswith(".pdf"):
            docs += PyPDFLoader(filepath).load()

        elif filename.lower().endswith(".docx"):
            docs += Docx2txtLoader(filepath).load()

        elif filename.lower().endswith(".pptx"):
            docs += UnstructuredPowerPointLoader(filepath).load()

        elif filename.lower().endswith(".xlsx"):
            docs += UnstructuredExcelLoader(filepath).load()

        elif filename.lower().endswith(".txt"):
            docs += TextLoader(filepath).load()

    return docs
