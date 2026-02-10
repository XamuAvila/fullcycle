import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings
load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")
COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME")
DATABASE_STRING = os.getenv("DATABASE_URL")

def ingest_pdf():
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(docs)
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )
    vectorstore = PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DATABASE_STRING,
        pre_delete_collection=True
        
    )
    return vectorstore

if __name__ == "__main__":
    ingest_pdf()
