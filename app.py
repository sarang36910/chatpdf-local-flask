from flask import Flask, request, render_template, jsonify, send_from_directory
import os
import uuid

# LangChain community + extras
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.llms import LlamaCpp

# ====== CONFIG ======
UPLOAD_FOLDER = "uploads"
MODEL_PATH = "./models/Phi-3-mini-4k-instruct-q4.gguf"  # make sure name matches file

app = Flask(__name__)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ====== GLOBAL STATE ======
vector_db = None
qa_chain = None
chat_memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# ====== ROUTES ======


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/upload", methods=["POST"])
def upload_pdf():
    global vector_db, qa_chain, chat_memory

    file = request.files.get("pdf")
    if not file:
        return jsonify({"error": "No PDF uploaded"}), 400

    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": f"Model not found at {MODEL_PATH}"}), 500

    # ---- Save PDF ----
    filename = f"{uuid.uuid4()}.pdf"
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(file_path)

    try:
        # ---- Load PDF ----
        loader = PyMuPDFLoader(file_path)
        documents = loader.load()

        # ---- Split into chunks ----
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_documents(documents)

        # ---- Embeddings + FAISS ----
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        vector_db = FAISS.from_documents(chunks, embeddings)

        # ---- Local LlamaCpp LLM ----
        llm = LlamaCpp(
            model_path=MODEL_PATH,
            n_ctx=2048,
            temperature=0.3,
            max_tokens=512,
            n_threads=4,      # adjust to your CPU cores
            verbose=False
        )

        # ---- Conversational QA chain ----
        global qa_chain
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=vector_db.as_retriever(search_kwargs={"k": 3}),
            memory=chat_memory,
            return_source_documents=False
        )

        return jsonify({
            "message": "PDF processed successfully. You can start chatting.",
            "filename": filename
        })

    except Exception as e:
        print("[UPLOAD ERROR]", e)
        return jsonify({"error": str(e)}), 500


@app.route("/chat", methods=["POST"])
def chat():
    global qa_chain

    if qa_chain is None:
        return jsonify({"response": "Please upload a PDF first."}), 400

    user_query = request.json.get("message", "").strip()
    if not user_query:
        return jsonify({"response": "Empty question."}), 400

    try:
        print("[QUERY]", user_query)
        result = qa_chain.invoke({"question": user_query})
        answer = result.get("answer", "")
        print("[ANSWER]", answer[:120])
        return jsonify({"response": answer})
    except Exception as e:
        print("[CHAT ERROR]", e)
        return jsonify({"response": f"Error occurred: {str(e)}"}), 500


if __name__ == "__main__":
    print(f"Model check: {MODEL_PATH} -> {'OK' if os.path.exists(MODEL_PATH) else 'MISSING'}")
    app.run(debug=True)
