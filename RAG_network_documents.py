from rich import print
from tools import *

source_directory = r"./docs"

print("|------------ Process PDF files...")

pages = process_documents_pages(source_directory)

print("|------------ Create text chunks...")

chunks = create_text_chunk(docs_pages=pages)

print(f"|----------------- Create Embedding... ")

# Compute embeddings (using batch encoding for efficiency)
chunks_embd, embeddings = generate_embeddings(chunks=chunks)

collection = store_embeddings(chunks=chunks_embd,embeddings=embeddings,collection_name="network_docs",db_path="./chromadb")