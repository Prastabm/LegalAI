# LegalAidAI - An AI-Powered Legal Assistant

LegalAidAI is a sophisticated, asynchronous **Retrieval-Augmented Generation (RAG)** system designed to answer complex legal questions based on a private corpus of **Indian legal documents**.  

It leverages:  
- A **fine-tuned SentenceTransformer (RoBERTa)** for highly accurate context retrieval.  
- **Google Gemini Pro** for generating reasoned, step-by-step answers.  

The system uses a **decoupled, microservice-style architecture**, making it scalable, fault-tolerant, and responsive. Real-time communication is handled via **WebSockets**, while heavy AI processing is offloaded to a background worker using **RabbitMQ**.

---

## 🚀 System Architecture

The application consists of multiple services that communicate asynchronously. This ensures the user interface is fast and never blocked by AI computations.

**Workflow:**

1. **Client (`client_test.py`)**
   - Interactive terminal client for submitting legal queries.
   - Maintains a persistent WebSocket connection with the API server.

2. **API Server (`api.py`)**
   - Receives queries over WebSocket.
   - Embeds queries using a **fine-tuned RoBERTa model**.
   - Retrieves relevant text chunks from **Qdrant** vector DB.
   - Sends a job (with `job_id`, query, and context) to RabbitMQ (`gemini_prompts`).
   - Provides immediate status updates back to the client.

3. **Gemini Worker (`worker.py`)**
   - Listens to `gemini_prompts` queue.
   - Builds a detailed **Chain-of-Thought prompt** for Gemini.
   - Sends prompt to **Google Gemini API**.
   - Receives answer and publishes it to `gemini_answers` queue.

4. **Real-Time Response**
   - API server listens for answers from `gemini_answers`.
   - Matches `job_id` to the client session.
   - Streams the final AI-generated answer back to the client over WebSocket.

---

## 🧠 Embedding Model Fine-Tuning

To improve retrieval in Indian legal contexts, a fine-tuned model is used.

**Base Model:** `sentence-transformers/nli-roberta-base-v2`  
**Fine-Tuned Output:** `./models/finetuned-legal-roberta`

**Steps:**
1. **Dataset Creation** – Build Q&A dataset from legal texts.  
2. **Triplet Generation** – Use `prepare_dataset.py` to create (`query`, `positive`, `negative`) examples.  
3. **Training** – Train with `MultipleNegativesRankingLoss` via `finetune.py`.  
4. **Result** – Significantly improved legal semantic retrieval.

---

## ⚙️ Installation & Setup

### Prerequisites
- Python **3.10+**
- Docker & Docker Compose
- Google Gemini API key

### 1. Clone Repository
```bash
git clone <your-repository-url>
cd <your-repository-name>
```

### 2. Setup Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment
Create a `.env` file in project root:
```
GOOGLE_API_KEY='your-api-key-here'
```

### 4. Start Infrastructure
```bash
# Start Qdrant
docker run -p 6333:6333 qdrant/qdrant

# Start RabbitMQ
docker run -d --name rabbitmq-server -p 5672:5672 -p 15672:15672 rabbitmq:3-management
```

Verify RabbitMQ: [http://localhost:15672](http://localhost:15672)  
(Default login: `guest` / `guest`)

### 5. Index Legal Documents
Put PDFs in `/legal_texts` and run:
```bash
python3 index_script.py --action index --recreate
```

### 6. Run the Application
Open **3 terminals**:

**Terminal 1 – Worker**
```bash
python3 worker.py
```

**Terminal 2 – API Server**
```bash
python3 api.py
```

**Terminal 3 – Client**
```bash
python3 client_test.py
```

Enter your legal query in the client terminal. The final AI-generated answer will be streamed back in real time.

---

## 📂 Project Structure
```
.
├── api.py              # API Server (WebSocket + retrieval)
├── client_test.py      # Interactive terminal client
├── worker.py           # Gemini background worker
├── index_script.py     # Index PDFs into Qdrant
├── prepare_dataset.py  # Build triplet dataset for fine-tuning
├── finetune.py         # Fine-tune embedding model
├── /legal_texts        # Place your legal PDFs here
├── /models             # Stores fine-tuned models
└── requirements.txt    # Python dependencies
```

---

## 📝 License
This project is intended for research and educational purposes.  
Check legal and ethical compliance before deploying in production.

