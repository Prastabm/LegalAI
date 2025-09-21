"""
LegalAidAi - Part 3: The Gemini Worker (Updated)
------------------------------------------------
- Consumes jobs from the 'gemini_prompts' queue.
- Queries the Gemini LLM for a reasoned answer.
- Publishes the final answer back to the 'gemini_answers' queue.
"""
import os
import pika
import json
import google.generativeai as genai
import time
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# CONFIGURATION
# =============================================================================
RABBITMQ_HOST = 'localhost'
RABBITMQ_PORT = 5672
PROMPT_QUEUE = 'gemini_prompts'  # Listen for jobs here
ANSWER_QUEUE = 'gemini_answers'  # Send answers here

GEMINI_API_KEY = os.getenv('GOOGLE_API_KEY')
if not GEMINI_API_KEY:
    raise ValueError("GOOGLE_API_KEY environment variable not set.")

genai.configure(api_key=GEMINI_API_KEY)
llm = genai.GenerativeModel('gemini-1.5-flash-latest')

# =============================================================================
# HELPER & PROMPT FUNCTIONS
# =============================================================================
def publish_answer(job_id: str, final_answer: str):
    """Publishes the final answer back to the answer queue."""
    try:
        connection = pika.BlockingConnection(pika.ConnectionParameters(host=RABBITMQ_HOST, port=RABBITMQ_PORT))
        channel = connection.channel()
        channel.queue_declare(queue=ANSWER_QUEUE, durable=True)
        message_body = json.dumps({"job_id": job_id, "final_answer": final_answer})
        channel.basic_publish(
            exchange='', routing_key=ANSWER_QUEUE, body=message_body,
            properties=pika.BasicProperties(delivery_mode=2)
        )
        print(f"    -> [✔] Published answer for job {job_id} to queue '{ANSWER_QUEUE}'.")
        connection.close()
    except pika.exceptions.AMQPConnectionError as e:
        print(f"    -> [❌] Failed to publish answer: {e}")

def build_gemini_prompt(query: str, context: list) -> str:
    # ... (prompt building logic is unchanged)
    context_str = "\n\n---\n\n".join([
        f"Source Document: {chunk['filename']}\n"
        f"Relevant Section Header: {chunk['header']}\n"
        f"Content: {chunk['text']}"
        for chunk in context
    ])
    prompt = f"""
    You are an expert legal AI assistant. Your task is to provide a clear, well-reasoned answer to a user's legal question based *only* on the provided legal text context. Do not use any external knowledge.

    Follow these steps rigorously (Chain of Thought):
    1.  **Analyze the User's Question:** First, break down the user's question to understand the core legal issue.
    2.  **Review the Provided Context:** Read through all the provided legal text snippets carefully and identify the most relevant parts.
    3.  **Synthesize the Answer:** Based on your analysis, construct a final answer. Start with a direct response, then explain your reasoning.
    4.  **Cite Your Sources:** Conclude by citing the source document(s) from the context.
    ---
    **User's Question:** "{query}"
    ---
    **Provided Legal Context:** {context_str}
    ---
    **Your Response (following the Chain of Thought):**
    """
    return prompt

# =============================================================================
# RABBITMQ WORKER LOGIC
# =============================================================================
def main():
    """Main worker function to connect to RabbitMQ and process messages."""
    while True:
        try:
            connection = pika.BlockingConnection(pika.ConnectionParameters(host=RABBITMQ_HOST, port=RABBITMQ_PORT))
            channel = connection.channel()
            channel.queue_declare(queue=PROMPT_QUEUE, durable=True)
            print(f" [*] Waiting for messages on queue '{PROMPT_QUEUE}'. To exit press CTRL+C")

            def callback(ch, method, properties, body):
                print("\n=========================================================")
                print(" [✔] Received a new job.")
                job_data = json.loads(body)
                job_id = job_data.get("job_id")
                query = job_data.get("query")
                context = job_data.get("context")

                if not all([job_id, query, context]):
                    print(" [❌] Invalid job data. Skipping.")
                    ch.basic_ack(delivery_tag=method.delivery_tag)
                    return

                print(f"    -> Job ID: {job_id}")
                print(f"    -> Query: {query}")

                prompt = build_gemini_prompt(query, context)
                print("    -> Querying Gemini LLM...")

                try:
                    response = llm.generate_content(prompt)
                    final_answer = response.text
                    print("    -> Received response from Gemini.")
                    publish_answer(job_id, final_answer)

                except Exception as e:
                    print(f" [❌] Error querying Gemini: {e}")
                    # Optionally publish an error message back
                    publish_answer(job_id, f"An error occurred while processing your request: {e}")

                ch.basic_ack(delivery_tag=method.delivery_tag)
                print(" [✔] Job complete.")
                print("=========================================================")

            channel.basic_qos(prefetch_count=1)
            channel.basic_consume(queue=PROMPT_QUEUE, on_message_callback=callback)
            channel.start_consuming()

        except pika.exceptions.AMQPConnectionError as e:
            print(f"❌ RabbitMQ connection failed: {e}. Retrying in 5 seconds...")
            time.sleep(5)
        except KeyboardInterrupt:
            print(' [!] Interrupted. Exiting.')
            break

if __name__ == '__main__':
    main()

