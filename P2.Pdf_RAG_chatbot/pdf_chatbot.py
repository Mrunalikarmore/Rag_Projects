
import streamlit as st
import tempfile
import os

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------
# 1. Page configuration
# --------------------------------

st.set_page_config(
    page_title="CHIT-CHAT PDF Assistant",
    page_icon="🌸",
    layout="wide"
)


# --------------------------------
# 2. Custom pink theme
# --------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #fff7f8;
}

h1, h2, h3 {
    color: #9f1239;
}

.stButton > button {
    background-color: #be123c;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #9f1239;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #ffe4e9;
}

[data-testid="stChatMessage"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# 3. Load Ollama models
# --------------------------------
# --------------------------------
# 3. Load Ollama models
# --------------------------------

@st.cache_resource
def load_models():
    llm = ChatOllama(
        model="qwen2.5:3b",
        temperature=0,
        num_ctx=4096,
        keep_alive="10m"
    )
    emb = OllamaEmbeddings(model="nomic-embed-text")
    return llm, emb

llm, embeddings = load_models()


# --------------------------------
# 4. Initialize session memory
# --------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# --------------------------------
# 5. App heading
# --------------------------------

st.title("🌸 CHIT-CHAT PDF Assistant")
st.caption("Upload a PDF and chat with it privately using local AI.")

st.divider()


# --------------------------------
# 6. Sidebar - PDF upload
# --------------------------------

with st.sidebar:

    st.header("📄 Your Document")

    uploaded_file = st.file_uploader(
        "Browse PDF from your laptop",
        type=["pdf"]
    )

    process_button = st.button(
        "Process PDF",
        use_container_width=True
    )

    st.divider()

    st.subheader("⚙️ Model Information")

    st.write("**LLM:** Qwen 2.5 3B")
    st.write("**Embeddings:** Nomic Embed Text")
    st.write("**Vector Database:** FAISS")
    st.write("**Storage:** Temporary / Session memory")

    st.divider()

    if st.button("🗑️ Clear Document & Chat",
                 use_container_width=True):

        st.session_state.vectorstore = None
        st.session_state.messages = []
        st.session_state.document_name = None

        st.rerun()


# --------------------------------
# 7. Process PDF temporarily
# --------------------------------


# --------------------------------
# 7. Process PDF temporarily
# --------------------------------

if process_button:

    if uploaded_file is None:
        st.warning("Please select a PDF first.")

    else:

        temp_pdf_path = None

        try:
            with st.spinner("Reading your PDF..."):

                # Create temporary PDF
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_pdf_path = temp_file.name

                # Extract PDF text
                loader = PyPDFLoader(temp_pdf_path)
                documents = loader.load()

                if not documents:
                    st.warning("No readable content found.")

                else:

                    st.info(f"PDF pages found: {len(documents)}")

                    # Split into chunks
                    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)

                    chunks = splitter.split_documents(documents)

                    st.info(f"Total text chunks: {len(chunks)}")

                    if not chunks:
                        st.warning("No text chunks found.")

                    else:

                        # Generate embeddings in batches
                        batch_size = 8
                        all_vectors = []

                        progress = st.progress(0)
                        status = st.empty()

                        total_batches = (
                            len(chunks) + batch_size - 1
                        ) // batch_size

                        for i in range(0, len(chunks), batch_size):

                            batch = chunks[i:i + batch_size]

                            batch_texts = [
                                doc.page_content for doc in batch
                            ]

                            batch_vectors = embeddings.embed_documents(
                                batch_texts
                            )

                            all_vectors.extend(batch_vectors)

                            completed = min(
                                i + batch_size,
                                len(chunks)
                            )

                            progress.progress(
                                completed / len(chunks)
                            )

                            status.write(
                                f"Creating embeddings: "
                                f"{completed}/{len(chunks)} chunks"
                            )

                        # Create FAISS vectorstore
                        text_embeddings = [
                            (doc.page_content, vector)
                            for doc, vector in zip(chunks, all_vectors)
                        ]

                        vectorstore = FAISS.from_embeddings(
                            text_embeddings=text_embeddings,
                            embedding=embeddings,
                            metadatas=[
                                doc.metadata for doc in chunks
                            ]
                        )

                        st.session_state.vectorstore = vectorstore
                        st.session_state.document_name = uploaded_file.name
                        st.session_state.messages = []

                        progress.progress(1.0)
                        status.success("PDF processing completed!")

                        st.success(
                            f"Successfully processed: {uploaded_file.name}"
                        )

        except Exception as e:
            st.error(f"Something went wrong: {e}")

        finally:

            # Delete temporary PDF
            if temp_pdf_path and os.path.exists(temp_pdf_path):
                os.remove(temp_pdf_path)


# --------------------------------
# 8. Show document status
# --------------------------------

if st.session_state.vectorstore is not None:

    st.success(
        f"Currently chatting with: {st.session_state.document_name}"
    )

else:

    st.info("Upload and process a PDF to start chatting.")


# --------------------------------
# 9. Display previous chat
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# 
# --------------------------------
# 10. Chat with PDF
# --------------------------------

if st.session_state.vectorstore is not None:

    question = st.chat_input("Ask something about your PDF...")

    if question:

        with st.chat_message("user"):
            st.write(question)

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("assistant"):

            try:
                with st.spinner("Searching your PDF..."):

                    # STEP 1: Retrieve relevant chunks
                    relevant_docs = (
                        st.session_state.vectorstore
                        .similarity_search(question, k=4)
                    )

                    # STEP 2: Check retrieved content
                    if not relevant_docs:
                        st.warning("No relevant content found.")
                        st.stop()

                    # STEP 3: Combine retrieved text
                    context = "\n\n".join(
                        doc.page_content
                        for doc in relevant_docs
                    )

                    # DEBUG: Display retrieved text
                    with st.expander("Debug: Retrieved PDF Text"):
                        st.write(context)

                    # STEP 4: Create a stronger prompt
                    prompt = f"""
You are a PDF question-answering assistant.

You have been provided with text extracted
from the user's uploaded PDF.

IMPORTANT RULES:
1. Answer using the provided PDF text only.
2. Never claim that no PDF was uploaded.
3. Do not ignore the provided context.
4. If the answer is not present in the text,
   say that the information was not found.
5. Give a simple and clear answer.

PDF CONTENT:
{context}

USER QUESTION:
{question}

YOUR ANSWER:
"""

                    # STEP 5: Generate answer (streaming)
                    answer = st.write_stream(
                    chunk.content for chunk in llm.stream(prompt)
                    )
                    # STEP 6: Display source pages
                    pages = sorted(set(
                        doc.metadata.get("page", 0) + 1
                        for doc in relevant_docs
                    ))

                    st.caption(
                        f"Source pages: {pages}"
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

            except Exception as e:
                st.error(f"Error: {e}")
