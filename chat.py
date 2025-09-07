import os
from rich import print
from ollama import chat
from dotenv import load_dotenv
from rich.prompt import Prompt
from tools import create_prompt, get_retriever, save_chat_logs, check_ollama

load_dotenv()

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
MODEL_NAME = os.getenv("MODEL_NAME")
TOP_K = int(os.getenv("TOP_K"))

check_ollama(MODEL_NAME)

retriever = get_retriever(CHROMA_DB_PATH, collection_name=COLLECTION_NAME, k=TOP_K)

messages = []

while True:
    query = Prompt.ask("[bold blue]<- You ->[/bold blue]")
    if query.lower() in ["/exit", "/quit", "/q"]:
        print("\n[red]Exiting...[/red]\n")
        save_chat_logs(messages)
        break
    
    if not query:
        print("[yellow]Empty query. Please type something.[/yellow]")
        continue

    # Retrieve context
    context_results = retriever.invoke(query)
    system_prompt, user_prompt = create_prompt(context_results, query)

    # replace previous system prompt if it exists
    if messages and messages[0]["role"] == "system":
        messages[0]["content"] = system_prompt
    else:
        messages.insert(0, {"role": "system", "content": system_prompt})

    # Add user query
    messages.append({"role": "user", "content": user_prompt})

    response = chat(
        model=MODEL_NAME,
        messages=messages,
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

    answer = response["message"]["content"]
    print(f"[green]<- Assistant ->:[/green]\n\n {answer} \n\n[green]<- end ->[/green]\n")

    # Save assistant reply to history
    messages.append({"role": "assistant", "content": answer})