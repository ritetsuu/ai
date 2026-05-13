import os
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline

# LOAD DOCUMENTS
documents = []

for file in os.listdir("data"):
    loader = TextLoader(f"data/{file}")
    documents.extend(loader.load())

# SPLIT TEXT
splitter = CharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

texts = splitter.split_documents(documents)

# EMBEDDINGS
embeddings = HuggingFaceEmbeddings()

# VECTOR DATABASE
db = Chroma.from_documents(texts, embeddings)

# AI MODEL
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)

print("AI Ready.")

while True:
    question = input("\nAsk: ")

    docs = db.similarity_search(question, k=2)

    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
Answer the question using the context below.

Context:
{context}

Question:
{question}
"""

    result = generator(
        prompt,
        max_length=200
    )

    print("\nAI:", result[0]["generated_text"])
