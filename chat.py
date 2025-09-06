from rich import print
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from ollama import chat
from tools import create_prompt

persist_dir = "./chroma_db"

# # Use the same embedding function as when you indexed
embedding_function = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-large-instruct")

# Load the collection as a LangChain Chroma vectorstore
vectorstore = Chroma(
    persist_directory=persist_dir,
    collection_name="network_docs",  # your collection name
    embedding_function=embedding_function
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})


# Use your local model
model_name = "llama3.2:3b"

# Define your text query
query = "can explain (PCS fault) error in interface display output"

# 1️⃣ Retrieve top-k chunks
context_results = retriever.invoke(query)

system_prompt, user_prompt = create_prompt(context_results, query)

response = chat(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            options={
            "temperature": 0.08,
            "top_p": 0.9,
            "repeat_penalty": 1.12,
            "num_predict": 2000,
            "top_k": 25,
            "frequency_penalty": 0.1,
            "presence_penalty": 0.05,
        }
        )

answer = response['message']['content']

print(answer)

