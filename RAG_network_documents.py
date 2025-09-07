from rich import print
from tools import *
from dotenv import load_dotenv
import os

load_dotenv()

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
DOCS_PATH = os.getenv("DOCS_PATH")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")


print("|------------ Process PDF files...")

# process PDFs files
pages = process_documents_pages(DOCS_PATH)

print("|------------ Create text chunks...")

# creating chunks
chunks = create_text_chunk(docs_pages=pages)

print(f"|----------------- Create Embedding... ")

# Compute embeddings
chunks_embd, embeddings = generate_embeddings(chunks=chunks, model_name=EMBEDDING_MODEL_NAME)

collection = store_embeddings(chunks=chunks_embd,embeddings=embeddings,collection_name=COLLECTION_NAME,db_path=CHROMA_DB_PATH)