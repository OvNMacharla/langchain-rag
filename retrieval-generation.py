import os

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_core.prompts import ChatPromptTemplate
#os.environ["GROQ_API_KEY"] = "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"

vector_db_path = "./vector-db"
collection_name = 'document_collection'

embedding = HuggingFaceEmbeddings()

llm = ChatGroq(
    model = 'llama-3.1-8b-instant',
    temperature=0.0
)

vector_store= Chroma(
    collection_name=collection_name,
    embedding_function=embedding,
    persist_directory=vector_db_path,
)

retriever = vector_store.as_retriever()


# prompt template
system_prompt = (
    "Use the given context to answer the question. "
    "If you don't know the answer, say you don't know. "
    "Keep the answer concise. "
    "Context: {context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}")
    ]
)

# combine retrieved docs + llm
question_answer_chain = create_stuff_documents_chain(
    llm,
    prompt
)

# retrieval qa chain
qa_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)

# invoke
query = 'what does the document say about the law'
response = qa_chain.invoke({"input": query})

print(response['answer'])
