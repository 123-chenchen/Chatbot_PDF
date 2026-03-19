import streamlit as st
from dotenv import load_dotenv
import os

from PyPDF2 import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_openai import ChatOpenAI

from htmlTemplates import css, bot_template, user_template


# ------------------ PDF PROCESSING ------------------ #
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text


def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200
    )
    return text_splitter.split_text(text)


def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.from_texts(text_chunks, embedding=embeddings)


# ------------------ LLM ------------------ #
def get_conversation_chain(vectorstore):
    # Dùng HuggingFace Inference API endpoint mới (OpenAI-compatible)
    llm = ChatOpenAI(
        base_url="https://router.huggingface.co/novita/v3/openai",
        api_key=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
        model="meta-llama/llama-3.1-8b-instruct",
        max_tokens=512,
        temperature=0.5,
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory
    )


# ------------------ CHAT ------------------ #
def handle_userinput(user_question):
    if st.session_state.conversation is None:
        st.warning("⚠️ Please upload and process documents first!")
        return

    response = st.session_state.conversation({"question": user_question})

    chat_history = response['chat_history']

    for i, message in enumerate(chat_history):
        if i % 2 == 0:
            st.write(user_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)
        else:
            st.write(bot_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)


# ------------------ MAIN ------------------ #
def main():
    load_dotenv()

    if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        st.error("❌ Missing HuggingFace API Token! Add HUGGINGFACEHUB_API_TOKEN to your .env file.")
        st.stop()

    st.set_page_config(page_title="Chat with PDF", page_icon="📄")
    st.write(css, unsafe_allow_html=True)

    # session state
    if "conversation" not in st.session_state:
        st.session_state.conversation = None

    st.header("📄 Chat with your PDF")

    user_question = st.text_input(
        "Ask a question about your documents:",
        disabled=st.session_state.conversation is None
    )

    if user_question:
        handle_userinput(user_question)

    # ------------------ SIDEBAR ------------------ #
    with st.sidebar:
        st.subheader("📂 Your documents")

        pdf_docs = st.file_uploader(
            "Upload PDFs",
            accept_multiple_files=True
        )

        if st.button("Process"):
            if not pdf_docs:
                st.warning("⚠️ Please upload at least one PDF")
                return

            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)

                if not raw_text.strip():
                    st.error("❌ Could not extract text from PDF")
                    return

                text_chunks = get_text_chunks(raw_text)
                vectorstore = get_vectorstore(text_chunks)

                st.session_state.conversation = get_conversation_chain(vectorstore)

                st.success("✅ Documents processed! You can now ask questions.")


# ------------------ RUN ------------------ #
if __name__ == "__main__":
    main()