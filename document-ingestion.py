# importing the dependencies
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# import nltk
# nltk.download('punkt_tab')


#configuration
docs_dir_path = "./docs"
document_loader = DirectoryLoader(docs_dir_path)

vector_db_path = "./vector-db"
collection_name = "document_collection"

#"loading embeding model"
embedding = HuggingFaceEmbeddings()

#directory loader
loader = DirectoryLoader(
    path = docs_dir_path,
    glob = './*.pdf',
    loader_cls = UnstructuredFileLoader
)

# load the documents
documents = loader.load()

# initialization the text splitter
text_splitter = CharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=500,
)

# splitting the text into smaller chunks
text_chunks = text_splitter.split_documents(documents)


vector_store = Chroma.from_documents(
    documents=text_chunks,
    embedding=embedding,
    persist_directory=vector_db_path,
    collection_name=collection_name
)
print(text_chunks)
print(vector_store)




