from langchain_ollama import OllamaLLM
from flask import Flask, render_template, request
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document
import os
from langchain.prompts import PromptTemplate
from scipy.spatial.distance import cosine
from langchain.text_splitter import RecursiveCharacterTextSplitter


app = Flask(__name__)

# Phase 1 - Indexing
# Loading and Splitting
def load_merged_documents(folder_path):
    faq_docs = []
    generic_docs = []

    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            path = os.path.join(folder_path, filename)
            loader = PyPDFLoader(path)
            pages = loader.load()
            full_text = "\n".join([page.page_content for page in pages])

            if "*Response*" in full_text and "*End*" in full_text:
                # Handle custom-formatted FAQ
                sections = full_text.split("# ")
                for section in sections:
                    if not section.strip():
                        continue
                    lines = section.splitlines()
                    title = lines[0].strip()
                    content = "\n".join(lines[1:]).strip()

                    if "*Response*" in content and "*End*" in content:
                        parts = content.split("*Response*", 1)[1].split("*End*", 1)
                        response = parts[0].strip()
                        questions = content.split("*Response*", 1)[0].strip()
                        full_text = f"{title}\n\n{questions}\n\nResponse:\n{response}"
                    else:
                        full_text = content
                        print("No response block found in:")

                    faq_docs.append(Document(page_content=full_text, metadata={"topic": title}))
            else:
                splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
                chunks = splitter.split_documents(pages)
                generic_docs.extend(chunks)

    combined_chunks = faq_docs + generic_docs
    return combined_chunks


documents = load_merged_documents("./data/")

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    model_kwargs={"device": "cpu"},
)

# Phase - Retrieval
vector_store = FAISS.from_documents(documents, embeddings)
llm = OllamaLLM(model="mistral:instruct")
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 6, "lambda_mult": 0.7})

prompt_template = """
You are a school helpdesk assistant. 

*Questions* are examples of questions that may correspond to the context. *Response* is the Response to the corresponding questions. 
Use only the context provided below to answer the question and COPYPASTE the ENTIRE words between the *Response* and the *End*. Remove the *Response* and *End* when answering.
Do NOT generate your own instructions or steps.

<context>
{context}
</context>

Question: {question}
"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=prompt_template,
)

chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    chain_type="stuff",
    combine_docs_chain_kwargs={"prompt": prompt},
)

# Retrieval Augmented Generation
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.form["user_input"]

    retrieved_docs = retriever.invoke(user_input)
    user_embedding = embeddings.embed_query(user_input)

    best_score = float("inf")
    best_response = None

    for doc in retrieved_docs:
        page = doc.page_content

        if "Response:" in page:
            response_text = page.split("Response:", 1)[1].strip()
            response_embedding = embeddings.embed_query(response_text)
            similarity = cosine(user_embedding, response_embedding)

            if similarity < best_score:
                best_score = similarity
                best_response = response_text

    if best_response and best_score < 0.4:
        return best_response
    else:
        result = chain.run(user_input)
        return result

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)