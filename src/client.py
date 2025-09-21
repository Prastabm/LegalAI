"""
A simple WebSocket client to test the LegalAidAi API server.
- Connects to the server.
- Prompts the user for a query via the terminal in a loop.
- Sends the query.
- Listens for status updates and the final answer for each query.
"""
import socketio
import time

# --- Configuration ---
SERVER_URL = 'http://localhost:5001'

# --- Client Setup ---
sio = socketio.Client()

@sio.event
def connect():
    """Handles the event when a connection is established."""
    print("✅ Connection established with the server.")

@sio.event
def disconnect():
    """Handles the event when the client is disconnected."""
    print("❌ Disconnected from the server.")

@sio.on('status')
def on_status(data):
    """Handles status update messages from the server."""
    print(f"   [Server Status] >> {data['message']}")

@sio.on('final_answer')
def on_final_answer(data):
    """Handles the final answer message from the server."""
    print("\n\n===================================")
    print("   [Final Answer Received] >>")
    print("===================================")
    print(data['answer'])
    # Disconnect after receiving the answer to end the wait() and allow the loop to continue
    sio.disconnect()

@sio.on('error')
def on_error(data):
    """Handles error messages from the server."""
    print(f"\n[SERVER ERROR] >> {data['message']}")
    # Disconnect on error to end the wait()
    sio.disconnect()


if __name__ == '__main__':
    # --- Main application loop ---
    while True:
        try:
            # 1. Get query from user input
            user_query = input("\nPlease enter your legal query (or type 'exit' to quit):\n> ")

            if not user_query.strip():
                print("Query cannot be empty. Please try again.")
                continue

            if user_query.strip().lower() in ['exit', 'quit']:
                print("Exiting client.")
                break

            # 2. Connect to the server for the current query
            print(f"\nAttempting to connect to the server at {SERVER_URL}...")
            sio.connect(SERVER_URL, transports=['websocket'])

            # 3. Emit the query after connection is established
            print(f"🚀 Sending query: '{user_query}'")
            sio.emit('send_query', {'query': user_query})

            # 4. Wait for the server to process and send back the answer.
            # The on_final_answer or on_error handlers will call disconnect(), which breaks this wait.
            sio.wait()

        except socketio.exceptions.ConnectionError as e:
            print(f"\n❌ Connection failed: {e}")
            print("   Please ensure the API server (api.py) is running. Retrying in 5 seconds...")
            time.sleep(5)
        except KeyboardInterrupt:
            print("\nInterrupted by user. Exiting.")
            if sio.connected:
                sio.disconnect()
            break
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            break

