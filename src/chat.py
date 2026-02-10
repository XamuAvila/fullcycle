import os
from dotenv import load_dotenv
from search import search_prompt
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_postgres import PGVector

load_dotenv()

COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME")
DATABASE_STRING = os.getenv("DATABASE_URL")

def main():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    store = PGVector(
        collection_name=COLLECTION_NAME,
        connection=DATABASE_STRING,
        embeddings=embeddings,
    )
    llm = ChatOpenAI(model="gpt-4o-mini")

    while True:
        pergunta = input("\nDigite sua pergunta (ou 'sair' para encerrar): ")
        if pergunta.strip().lower() in ("sair", "exit", "quit"):
            break

        resultados = store.similarity_search(pergunta, k=10)
        contexto = "\n\n".join(doc.page_content for doc in resultados)

        prompt = search_prompt(contexto=contexto, pergunta=pergunta)
        resposta = llm.invoke(prompt)

        print(f"\n{resposta.content}")

if __name__ == "__main__":
    main()
