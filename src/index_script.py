"""
LegalAidAi - Part 1: The Indexer
---------------------------------
- Reads PDFs from a directory.
- Creates embeddings locally using a SentenceTransformer model fine-tuned for NLI.
- Stores embeddings and metadata (text, filename, header) in Qdrant.
- This is a standalone script to be run once to populate the vector database.
"""

import os
import fitz  # PyMuPDF
from tqdm import tqdm
from typing import List, Dict, Tuple
import uuid
import re
import argparse
from pathlib import Path

# Qdrant
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

# Local embeddings
from sentence_transformers import SentenceTransformer

# =============================================================================
# CONFIGURATION
# =============================================================================
# Assumes a 'legal_texts' folder in the same directory as the script
PDF_DIR = "/Users/prastabmukhopadhyay/PycharmProjects/LegalAidAi/legal_texts"
DATABASE_COLLECTION_NAME = "legal_guidelines_v3"
# ✨ SYNCED MODEL: Using the same NLI model as the API server.
LOCAL_MODEL_NAME = "/Users/prastabmukhopadhyay/PycharmProjects/LegalAidAi/models/finetuned-legal-roberta"

QDRANT_URL = "http://localhost:6333"
QDRANT_CLIENT = QdrantClient(url=QDRANT_URL, timeout=60)

# =============================================================================
# MODEL LOADING
# =============================================================================
print(f"🧠 Loading retriever model: {LOCAL_MODEL_NAME}...")
embedding_model = SentenceTransformer(LOCAL_MODEL_NAME)
EMBEDDING_DIM = embedding_model.get_sentence_embedding_dimension()
print(f"✅ Retriever model loaded. Embedding dimension: {EMBEDDING_DIM}")


# =============================================================================
# HELPER FUNCTIONS FOR HIERARCHICAL CONTEXT
# =============================================================================
def map_filename_to_topic(filename: str) -> str:
    """Maps a PDF filename to a broader legal topic."""
    filename_lower = filename.lower()
    if "contract" in filename_lower or "sale" in filename_lower or "ghose" in filename_lower:
        return "Contract and Sales Law"
    if "companies" in filename_lower or "solomon" in filename_lower or "turquand" in filename_lower:
        return "Corporate and Company Law"
    if "constitution" in filename_lower:
        return "Constitutional Law"
    if "ongc" in filename_lower:
        return "Arbitration and Dispute Resolution"
    return "General Legal Document"

def create_embeddings_for_chunks(chunks: List[Dict[str, str]], filename: str) -> List[List[float]]:
    """Generates embeddings using a hierarchical, domain-aware prompt format."""
    topic = map_filename_to_topic(filename)
    # This structure MUST match the structure used in `search_qdrant` in the API server
    texts_to_embed = [
        (
            f"Topic: {topic}\n"
            f"Section: {chunk['header']}\n"
            f"Content: {chunk['text']}"
        )
        for chunk in chunks
    ]
    embeddings = embedding_model.encode(
        texts_to_embed, batch_size=32, show_progress_bar=True
    )
    return embeddings.tolist()

# =============================================================================
# UTILITY AND TEXT PROCESSING FUNCTIONS
# =============================================================================
def recreate_collection(collection_name: str, vector_size: int):
    """Drops and recreates a Qdrant collection to ensure a fresh start."""
    print(f"🗑️ Dropping collection '{collection_name}' (if it exists)...")
    try:
        QDRANT_CLIENT.delete_collection(collection_name)
    except Exception as e:
        print(f"   (Collection did not exist or another error occurred: {e})")
    print(f"🗄️ Creating new collection '{collection_name}' with vector size {vector_size}")
    QDRANT_CLIENT.recreate_collection(
        collection_name=collection_name,
        vectors_config=qdrant_models.VectorParams(
            size=vector_size,
            distance=qdrant_models.Distance.COSINE
        ),
    )
    print("✅ Collection created successfully.")

def extract_text_with_structure(pdf_path: str) -> List[Tuple[str, str]]:
    """Extracts text and associates it with the nearest preceding header."""
    doc = fitz.open(pdf_path)
    structured_text = []
    current_header = "General Content"
    header_regex = re.compile(r"^(?:CHAPTER\s+[IVXLCDM]+\b|PART\s+[A-Z]+\b|\d{1,3}[A-Z]?\.\s|SCHEDULE\s+[IVXLCDM]+\b)")
    for page in doc:
        text = page.get_text("text")
        lines = text.split('\n')
        current_block = ""
        for line in lines:
            line = line.strip()
            if not line: continue
            if header_regex.match(line) and len(line) < 150:
                if current_block:
                    structured_text.append((current_header, current_block.strip()))
                current_block = ""
                current_header = line
            else:
                current_block += line + " "
        if current_block:
            structured_text.append((current_header, current_block.strip()))
    doc.close()
    return structured_text

def chunk_and_contextualize(structured_text: List[Tuple[str, str]]) -> List[Dict[str, str]]:
    """Splits text blocks by paragraphs to create more semantically coherent chunks."""
    contextual_chunks = []
    for header, content in structured_text:
        paragraphs = re.split(r'\n\s*\n', content)
        for p in paragraphs:
            p_stripped = p.strip()
            if len(p_stripped) > 50:
                contextual_chunks.append({"text": p_stripped, "header": header})
    return contextual_chunks

def store_in_qdrant(collection_name: str, chunks: List[Dict[str, str]], embeddings: List[List[float]], filename: str):
    """Stores chunks and their embeddings in Qdrant."""
    if not chunks: return
    points = [
        qdrant_models.PointStruct(
            id=str(uuid.uuid4()),
            vector=emb,
            payload={
                "filename": filename,
                "header": chunk.get('header', 'General Content'),
                "text": chunk['text']
            }
        ) for chunk, emb in zip(chunks, embeddings)
    ]
    print(f"📥 Storing {len(points)} points in Qdrant...")
    QDRANT_CLIENT.upsert(
        collection_name=collection_name, points=points, wait=True
    )
    print("✅ Storage complete.")

# =============================================================================
# MAIN WORKFLOW
# =============================================================================
def index_documents(pdf_dir: str, collection_name: str, force_recreate: bool = False):
    """Main function to process and index all PDFs in a directory."""
    if not os.path.exists(pdf_dir):
        print(f"❌ Error: PDF directory not found at '{pdf_dir}'")
        return

    if force_recreate:
        recreate_collection(collection_name, EMBEDDING_DIM)

    pdf_files = [f for f in os.listdir(pdf_dir) if f.endswith(".pdf")]
    print(f"📚 Found {len(pdf_files)} PDF files in '{pdf_dir}'")

    for idx, pdf_file in enumerate(pdf_files, start=1):
        pdf_path = os.path.join(pdf_dir, pdf_file)
        print(f"\n--- Processing {idx}/{len(pdf_files)}: {pdf_file} ---")
        try:
            structured_text = extract_text_with_structure(pdf_path)
            contextual_chunks = chunk_and_contextualize(structured_text)
            if not contextual_chunks:
                print("⚠️ No valid chunks generated, skipping PDF.")
                continue
            embeddings = create_embeddings_for_chunks(contextual_chunks, pdf_file)
            store_in_qdrant(collection_name, contextual_chunks, embeddings, pdf_file)
        except Exception as e:
            print(f"❌ Unexpected error while processing {pdf_file}: {e}")
            continue

    info = QDRANT_CLIENT.get_collection(collection_name)
    print(f"\n🎉 Indexing complete. Total points in collection '{collection_name}': {info.points_count}")

# =============================================================================
# COMMAND-LINE INTERFACE
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LegalAidAi PDF Indexing System")
    parser.add_argument(
        "--action", type=str, choices=['index'], required=True,
        help="The action to perform: 'index' to process PDFs."
    )
    parser.add_argument(
        "--recreate", action='store_true',
        help="If set, delete and recreate the collection before indexing."
    )
    args = parser.parse_args()

    print("🚀 Starting LegalAidAi PDF Indexing System")
    print("-" * 50)

    if args.action == 'index':
        index_documents(PDF_DIR, DATABASE_COLLECTION_NAME, args.recreate)

    print("-" * 50)
    print("✅ System finished.")

