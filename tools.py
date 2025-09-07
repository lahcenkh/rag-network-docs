import os
import sys
import uuid
import json
import chromadb
import requests
import numpy as np
from tqdm import tqdm
from rich import print
from typing import List
from pathlib import Path
from datetime import datetime
from typing import List, Dict
from langchain_chroma import Chroma
from concurrent.futures import ThreadPoolExecutor
from unstructured.partition.auto import partition
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter
)

def process_documents_pages(source_dir: str) -> List[Dict]:
   
   def process_single_file(file_path):
       file_pages = []
       print("|-------------- processing file:", file_path)
       elements = partition(str(file_path), languages=["en"])
       
       product = file_path.parent.name
       doc_id = str(uuid.uuid4())
       
       page_texts = {}
       for el in elements:
           page_number = getattr(el.metadata, "page_number", None)
           page_number = int(page_number) if page_number is not None else 1
           page_texts.setdefault(page_number, []).append(str(el))
       
       for page_number, texts in page_texts.items():
           combined_text = " ".join(texts).strip()
           file_pages.append({
               "text": combined_text,
               "source": str(file_path),
               "file_name": file_path.name,
               "file_type": file_path.suffix,
               "product": product,
               "page_number": page_number,
               "doc_id": doc_id
           })
       return file_pages
   
   file_paths = [file_path for file_path in Path(source_dir).rglob('*') if file_path.is_file()]
   
   pages = []
   with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
       results = executor.map(process_single_file, file_paths)
       for file_pages in results:
           pages.extend(file_pages)
   
   return pages

class ChunkingStrategy:
    def __init__(self, method: str = 'recursive', encoding_name: str = "cl100k_base", 
                 chunk_size: int = 300, chunk_overlap: int = 50):

        self.method = method
        self.encoding_name = encoding_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, text: str) -> List[str]:
 
        if self.method == 'fixed':
            splitter = CharacterTextSplitter.from_tiktoken_encoder(
                encoding_name=self.encoding_name, 
                chunk_size=self.chunk_size, 
                chunk_overlap=self.chunk_overlap
            )
            return splitter.split_text(text)
        elif self.method == 'recursive':
            splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name=self.encoding_name, 
                chunk_size=self.chunk_size, 
                chunk_overlap=self.chunk_overlap
            )
            return splitter.split_text(text)
        else:
            raise ValueError("Unknown chunking method: choose 'fixed' or 'recursive'.")

def reformat(chroma_results: dict) -> list:

    reformatted = []
    
    # Get the lists from the results. They are expected to be lists of lists.
    metadatas = chroma_results.get("metadatas", [])
    documents = chroma_results.get("documents", [])
    distances = chroma_results.get("distances", [])
    
    # Loop over each group (each inner list represents one set of matches)
    chunk_index = 1
    for meta_group, doc_group, distance_group in zip(metadatas, documents, distances):
        # Iterate over each item in the inner lists
        for meta, text, distance in zip(meta_group, doc_group, distance_group):
            item = {
                "chunk_index": chunk_index,
                "chunk_id": meta.get("chunk_id"),
                "doc_id": meta.get("doc_id"),
                "page_number": meta.get("page_number"),
                "source": meta.get("source"),
                "product": meta.get("product"),
                "text": text,
                "distance": distance,
                "score": 1 - distance
            }
            reformatted.append(item)
            chunk_index += 1
    
    return reformatted

def create_text_chunk(docs_pages, chunk_size=300, chunk_overlap=50):
    chunker = ChunkingStrategy(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    all_chunks = []

    for page in docs_pages:
        chunks = chunker.chunk_document(page["text"])
        
        for chunk in chunks:
            all_chunks.append({
                "id": str(uuid.uuid4()),
                "text": chunk,
                "metadata": {
                    "source": page["source"],
                    "doc_id": page["doc_id"],
                    "file_name": page["file_name"],
                    "file_type": page["file_type"],
                    "product": page["product"],
                    "page_number": page["page_number"],
                    "chunk_method": chunker.method
                }
            })

    print(f"|----------------- Created {len(all_chunks)} text chunks.")

    return all_chunks

def generate_embeddings(chunks, model_name):

    # Gather all chunk texts
    chunk_texts = [chunk["text"] for chunk in chunks]

    print("|----------------- Creating embeddings...")

    # Load embedding model
    embed_model = SentenceTransformer(model_name)

    # Compute embeddings efficiently (batch)
    embeddings = embed_model.encode(chunk_texts, convert_to_numpy=True, show_progress_bar=True)

    # Attach embeddings to chunks
    for i, chunk in enumerate(chunks):
        chunk["embedding"] = embeddings[i].tolist()

    print(f"|----------------- Embeddings generated for {len(chunks)} chunks.")

    return chunks, embeddings

def store_embeddings(chunks, embeddings, collection_name, db_path, batch_size=5000):
    
    # Ensure database path exists
    os.makedirs(db_path, exist_ok=True)
    
    # Initialize ChromaDB client
    chroma_client = chromadb.PersistentClient(path=db_path)
    collection = chroma_client.get_or_create_collection(name=collection_name)
    
    print(f"|-------------- Storing embeddings into collection: {collection_name}")
    print(f"|-------------- Total items to store: {len(chunks)}")
    print(f"|-------------- Batch size: {batch_size}")
    
    # Process data in batches
    total_batches = (len(chunks) + batch_size - 1) // batch_size
    
    for i in tqdm(range(0, len(chunks), batch_size), desc="Storing batches"):
        # Calculate batch end index
        end_idx = min(i + batch_size, len(chunks))
        
        # Extract batch data
        batch_chunks = chunks[i:end_idx]
        batch_embeddings = embeddings[i:end_idx]
        
        # Prepare batch data for ChromaDB
        batch_ids = [chunk["id"] for chunk in batch_chunks]
        batch_metadatas = [chunk["metadata"] for chunk in batch_chunks]
        batch_documents = [chunk["text"] for chunk in batch_chunks]
        
        try:
            # Add batch to collection
            collection.add(
                ids=batch_ids,
                embeddings=batch_embeddings.tolist(),
                metadatas=batch_metadatas,
                documents=batch_documents
            )
            
        except Exception as e:
            print(f"|-------------- Error storing batch {(i//batch_size) + 1}: {str(e)}")
            raise e
    
    print("|------------- All embeddings successfully stored in ChromaDB.")
    return collection

def create_prompt(context_results, query):
    """
    Optimized prompt creation for small LLMs (1B-3B parameters)
    Prevents sources listing when information is not found
    """
    # Handle empty context case
    if not context_results:
        system_prompt = """You are a network engineer assistant.

RULE: You have NO documentation. You CANNOT answer technical questions.

RESPONSE: "I don't have the documentation needed to answer this question. Please provide relevant documentation first." """

        user_prompt = f"""Question: {query}

Documentation: None available.

Response:"""
        
        return system_prompt, user_prompt
    
    # Process context results
    context_text = ""
    source_list = []
    
    for i, result in enumerate(context_results, 1):
        # Extract attributes safely
        source = getattr(result, 'source', result.metadata.get('source', f'Doc{i}'))
        page = getattr(result, 'page_number', result.metadata.get('page_number', '?'))
        product = getattr(result, 'product', result.metadata.get('product', 'General'))
        text = getattr(result, 'text', getattr(result, 'page_content', ''))
        
        # Clean and limit text length for smaller models
        clean_text = text.strip()[:500]
        
        context_text += f"[{i}] {clean_text}\n\n"
        source_list.append(f"[{i}] {source} p.{page} ({product})")
    
    # System prompt with examples to prevent source listing when info not found
    system_prompt = """You are a network engineer assistant.

RULES:
1. Answer ONLY using the provided documentation
2. Use citations [1], [2], etc. ONLY when you actually use information
3. If information not found, say "Not found in documentation" with NO sources

EXAMPLES:

When info IS found:
"The device supports OSPF routing [1] and has 24 ports [2].
Sources: [1] Manual p.8 [2] Datasheet p.15"

When info is NOT found:
"Not found in documentation. The provided documentation does not contain information about BGP configuration."

CRITICAL: NEVER list sources if you didn't use the information."""

    # User prompt with clear conditional instructions
    user_prompt = f"""DOCUMENTATION:
{context_text}

AVAILABLE SOURCES:
{chr(10).join(source_list)}

QUESTION: {query}

RESPONSE FORMAT:
- If relevant info found: Answer with citations + "Sources:" section
- If info NOT found: "Not found in documentation" + brief explanation + NO sources section

ANSWER:"""

    return system_prompt, user_prompt

def get_retriever(persist_dir, collection_name, k=5):
    embedding_function = HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-large-instruct"
    )

    vectorstore = Chroma(
        persist_directory=persist_dir,
        collection_name=collection_name,
        embedding_function=embedding_function
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever

def save_chat_logs(messages):
    """Save chat logs in JSON and Markdown formats"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_file = f"chat_logs/chat_log_{timestamp}.json"
    md_file = f"chat_logs/chat_log_{timestamp}.md"

    # JSON log
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(messages, f, indent=2, ensure_ascii=False)
    print(f"[green]JSON chat log saved to {json_file}[/green]")

    # Markdown log
    with open(md_file, "w", encoding="utf-8") as f:
        for msg in messages:
            role = "You" if msg["role"] == "user" else "Assistant" if msg["role"] == "assistant" else "System"
            f.write(f"**{role}:** {msg['content']}\n\n")
    print(f"[green]Markdown chat log saved to {md_file}[/green]")

# Store embeddings and chuncks
def save_embeddings_numpy(chunks, embeddings, base_filepath):
    # Save embeddings as compressed numpy array
    np.savez_compressed(f'{base_filepath}_embeddings.npz', embeddings=embeddings)
    
    # Save chunks metadata as JSON
    chunks_data = [{k: v for k, v in chunk.items() if k != 'embedding'} for chunk in chunks]
    with open(f'{base_filepath}_chunks.json', 'w', encoding='utf-8') as f:
        json.dump(chunks_data, f, ensure_ascii=False, indent=2)
    
    print(f"Embeddings saved to {base_filepath}_embeddings.npz and {base_filepath}_chunks.json")

# Load embeddings and chuncks
def load_embeddings_numpy(embeding_filepath, chunks):
    # Load embeddings
    embeddings_data = np.load(embeding_filepath)
    embeddings = embeddings_data['embeddings']
    
    # Load chunks
    with open(chunks, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    # Reattach embeddings to chunks
    for i, chunk in enumerate(chunks):
        chunk['embedding'] = embeddings[i].tolist()
    
    return chunks, embeddings

def check_ollama(model_name):
    url = "http://localhost:11434/api/tags"
    try:
        response = requests.get(url, timeout=3)
        response.raise_for_status()
        data = response.json()
        
        models = [m["name"] for m in data.get("models", [])]

        if not models:
            print("[yellow]⚠️ Ollama is running but no models are installed.[/yellow]")
        elif model_name not in models:
            print(f"[yellow]⚠️ the {model_name} is not installed.[/yellow]")
            print("[bold blue]Installed models:[/bold blue]")
            for m in models:
                print(f"  • {m}")
        else:
            print("[green]✅ Ollama is running.[/green]")
            print(f"[green]✅ {model_name} is Installed[/green]")

        return models

    except requests.exceptions.ConnectionError:
        print("[red]❌ Ollama is not running. Please start Ollama.[/red]")
        sys.exit(1)
    except Exception as e:
        print(f"[red]❌ Error checking Ollama API: {e}[/red]")
        sys.exit(1)
