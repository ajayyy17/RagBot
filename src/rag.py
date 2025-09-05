from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
import os 
from dotenv import load_dotenv

load_dotenv()

def load_rag():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = FAISS.load_local("vectorstore", embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    template = """
    You are an expert assistant in health insurance.
    Use the retrieved context to answer the question in detail.
    Your response must be between 400 and 500 words.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    prompt = PromptTemplate(template=template, input_variables = ["context", "question"])

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1)

    #Retrieval QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm = llm,
        retriever = retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )

    return qa_chain

if __name__ == "__main__":
    rag = load_rag()
    query = "Penal Interest Provision"
    response = rag.invoke(query)
    print("Response: \n", response)


