from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_community.vectorstores import AzureSearch
from dotenv import load_dotenv
import os
 
load_dotenv()

AZURE_OPENAI_ENDPOINT = os.getenv("ENDPOINT")
AZURE_OPENAI_KEY = os.getenv("OPENAI_TOKEN")
AZURE_OPENAI_API_VERSION = "2024-12-01-preview"
CHAT_DEPLOYMENT = "balaji-gpt5"
EMBED_DEPLOYMENT = "text-embedding-gpt"
 
AZURE_SEARCH_ENDPOINT = "https://rag-service-bala.search.windows.net"
AZURE_SEARCH_KEY = os.getenv("SEARCH_KEY")
AZURE_SEARCH_INDEX = "rag-1770209280422"
 
llm = AzureChatOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_deployment=CHAT_DEPLOYMENT,
    temperature=0.3
)
 
emb = AzureOpenAIEmbeddings(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_deployment=EMBED_DEPLOYMENT
)
 
vector_store = AzureSearch(
    azure_search_endpoint=AZURE_SEARCH_ENDPOINT,
    azure_search_key=AZURE_SEARCH_KEY,
    index_name=AZURE_SEARCH_INDEX,
    embedding_function=emb.embed_query
)
 
q = input("Enter your question: ").strip()
 
retrieved_docs = vector_store.similarity_search(q, k=4)
 
ctx = "\n\n".join(d.page_content for d in retrieved_docs)
 
prompt = f"""You are a helpful assistant.
Use ONLY the given context to answer.
If the answer is not in the context, reply exactly: "I don't know."
 
Context:
{ctx}
 
Question:
{q}
 
Answer:
"""
 
ans = llm.invoke(prompt)
 
print("\n--- ANSWER ---")
print(ans.content)
 
print("\n--- SOURCES ---")
for i, d in enumerate(retrieved_docs, 1):
    print(f"[{i}] {d.metadata}")