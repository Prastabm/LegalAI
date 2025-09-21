"""
LegalAidAi - Part 2: The WebSocket API Server
---------------------------------------------
- Manages real-time, persistent connections with clients using Flask-SocketIO.
- Listens for queries, searches Qdrant, and publishes jobs to RabbitMQ.
- Runs a background thread to listen for final answers from the worker.
- Pushes the final answer back to the correct client over its WebSocket.
"""
# ✨ FIX: Import and apply eventlet monkey-patching at the very top
import eventlet
eventlet.monkey_patch()

import pika
import json
import uuid
import threading
import time
from flask import Flask, request
from flask_socketio import SocketIO, emit
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# CONFIGURATION
# =============================================================================
QDRANT_URL = "http://localhost:6333"
DATABASE_COLLECTION_NAME = "legal_guidelines_v3"
# ✨ NEW MODEL: Using a model fine-tuned for semantic similarity (NLI).
LOCAL_MODEL_NAME = "/Users/prastabmukhopadhyay/PycharmProjects/LegalAidAi/models/finetuned-legal-roberta"
TOP_K_RETRIEVAL = 5

RABBITMQ_HOST = 'localhost'
RABBITMQ_PORT = 5672
PROMPT_QUEUE = 'gemini_prompts'  # Queue for sending jobs to worker
ANSWER_QUEUE = 'gemini_answers'  # Queue for receiving answers from worker

# =============================================================================
# INITIALIZATION
# =============================================================================
app = Flask(__name__)
socketio = SocketIO(app, async_mode='eventlet', cors_allowed_origins="*")

print("🧠 Loading retriever model for API...")
embedding_model = SentenceTransformer(LOCAL_MODEL_NAME)
qdrant_client = QdrantClient(url=QDRANT_URL)
print("✅ API Server models loaded.")

job_to_sid_map = {}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def search_qdrant(query: str, top_k: int) -> list:
    """Searches Qdrant using the hierarchical prompt format."""
    prefixed_query = (
        f"Topic: General Legal Query\n"
        f"Section: User Question\n"
        f"Content: {query}"
    )
    query_embedding = embedding_model.encode(prefixed_query).tolist()

    search_result = qdrant_client.search(
        collection_name=DATABASE_COLLECTION_NAME,
        query_vector=query_embedding,
        limit=top_k
    )
    context = [{
        "text": point.payload["text"], "header": point.payload["header"],
        "filename": point.payload["filename"], "score": point.score
    } for point in search_result]
    return context

def publish_to_rabbitmq(queue_name: str, job_data: dict):
    """Publishes a job message to a specified RabbitMQ queue."""
    try:
        connection = pika.BlockingConnection(pika.ConnectionParameters(host=RABBITMQ_HOST, port=RABBITMQ_PORT))
        channel = connection.channel()
        channel.queue_declare(queue=queue_name, durable=True)
        message = json.dumps(job_data)
        channel.basic_publish(
            exchange='', routing_key=queue_name, body=message,
            properties=pika.BasicProperties(delivery_mode=2)
        )
        connection.close()
        return True
    except pika.exceptions.AMQPConnectionError as e:
        print(f"❌ RabbitMQ Connection Error: {e}")
        return False

# =============================================================================
# WEBSOCKET HANDLERS
# =============================================================================
@socketio.on('connect')
def handle_connect():
    print(f"✅ Client connected with session ID: {request.sid}")

@socketio.on('disconnect')
def handle_disconnect():
    print(f"❌ Client disconnected: {request.sid}")

@socketio.on('send_query')
def handle_query(data):
    """Handles incoming queries from clients over WebSocket."""
    user_query = data.get('query')
    if not user_query:
        emit('error', {'message': 'Query not provided'})
        return

    print(f"\n[>] Received query from {request.sid}: {user_query}")
    emit('status', {'message': 'Query received. Searching for context...'})

    context_chunks = search_qdrant(user_query, TOP_K_RETRIEVAL)
    if not context_chunks:
        emit('error', {'message': 'Could not find relevant context.'})
        return

    print(f"    -> Found {len(context_chunks)} relevant chunks.")
    emit('status', {'message': f'Found {len(context_chunks)} relevant documents. Sending to AI for processing...'})

    job_id = str(uuid.uuid4())
    job_to_sid_map[job_id] = request.sid

    job = {"job_id": job_id, "query": user_query, "context": context_chunks}

    if not publish_to_rabbitmq(PROMPT_QUEUE, job):
        emit('error', {'message': 'Failed to queue the job.'})
        return

    print(f" [✔] Sent job {job_id} to worker.")

# =============================================================================
# RABBITMQ ANSWER LISTENER (Runs in a background thread)
# =============================================================================
def listen_for_answers():
    """Connects to RabbitMQ and listens for final answers from the worker."""
    while True:
        try:
            connection = pika.BlockingConnection(pika.ConnectionParameters(host=RABBITMQ_HOST, port=RABBITMQ_PORT))
            channel = connection.channel()
            channel.queue_declare(queue=ANSWER_QUEUE, durable=True)
            print(f" [*] Answer listener started on queue '{ANSWER_QUEUE}'.")

            def callback(ch, method, properties, body):
                answer_data = json.loads(body)
                job_id = answer_data.get("job_id")
                final_answer = answer_data.get("final_answer")
                sid = job_to_sid_map.get(job_id)

                if sid:
                    print(f" [✔] Received answer for job {job_id}. Sending to client {sid}.")
                    socketio.emit('final_answer', {'answer': final_answer}, room=sid)
                    del job_to_sid_map[job_id]
                else:
                    print(f" [⚠️] Received answer for unknown or disconnected job {job_id}.")

                ch.basic_ack(delivery_tag=method.delivery_tag)

            channel.basic_consume(queue=ANSWER_QUEUE, on_message_callback=callback)
            channel.start_consuming()
        except pika.exceptions.AMQPConnectionError:
            print("Answer listener: RabbitMQ connection failed. Retrying in 5s...")
            time.sleep(5)

# =============================================================================
# MAIN
# =============================================================================
if __name__ == '__main__':
    answer_thread = threading.Thread(target=listen_for_answers)
    answer_thread.daemon = True
    answer_thread.start()

    print("🚀 Starting WebSocket API Server...")
    socketio.run(app, host='0.0.0.0', port=5001)

