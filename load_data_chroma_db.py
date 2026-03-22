from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import openai
import chromadb
#client = chromadb.PersistentClient(path="./chroma_db")
#collection = client.get_or_create_collection(name="collection1")
loader = WebBaseLoader(
    web_paths=["https://speaksights.com"]
)
docs = loader.load()


# Split
# Overlap of 200 characters to maintain context across chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

print(splits[0])
print(splits[1])
print(splits[2])


from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

vectorstore = Chroma(collection_name="speak_sites_info", embedding_function=embeddings, persist_directory="./chroma_speak_sites")
vectorstore.add_documents(documents=splits)

print(vectorstore._collection.count())  # Check total stored chunks