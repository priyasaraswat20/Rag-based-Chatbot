import os
from dotenv import load_dotenv
import streamlit as st
import warnings
warnings.filterwarnings("ignore", message="Core Pydantic V1 functionality")
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")



# upload pdf file
st.header("my chatbot")
 
#sidebar

with st.sidebar:
    st.title("your documents")
    file=st.file_uploader("upload your pdf file", type="pdf")

#Extract the text from the pdf file
if file is not None:
    pdf_reader = PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
   # st.write(text) 

#break it into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n"],
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )   
    chunks = text_splitter.split_text(text)
   # st.write(chunks)             

#create embeddings
  
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


    
#creating vector store -FAISS    
    vector_store = FAISS.from_texts(chunks, embeddings)

#get user question
    user_question = st.text_input("ask a question about your document")

#do similarity search
    if user_question:
        docs = vector_store.similarity_search(user_question)
        st.write(docs)

#define model
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY)         
  #output 
  
        prompt = ChatPromptTemplate.from_template("Answer the following question based only on the provided context: {context} Question: {input}")
        retriever = vector_store.as_retriever()
        chain = {"context": retriever, "input": RunnablePassthrough()} | prompt | llm | StrOutputParser()
        response = chain.invoke(user_question)
        st.write(response) 




      

 