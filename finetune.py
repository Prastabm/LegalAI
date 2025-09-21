"""
LegalAidAi - Fine-Tuning Script
--------------------------------
- Loads a pre-trained sentence-transformer model.
- Reads a custom dataset of legal (query, positive_context, negative_context) triplets.
- Fine-tunes the model to better understand legal semantic relevance.
- Saves the newly trained, specialized model to a local directory.
"""
import pandas as pd
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

# =============================================================================
# CONFIGURATION
# =============================================================================
# The base model we want to fine-tune
BASE_MODEL_NAME = '/Users/prastabmukhopadhyay/PycharmProjects/LegalAidAi/models/finetuned-legal-roberta'
# Path to your CSV dataset (created by prepare_dataset.py)
TRAIN_DATASET_PATH = '/Users/prastabmukhopadhyay/PycharmProjects/LegalAidAi/legal_texts/legal_triplets.csv'
# Path where the fine-tuned model will be saved
FINETUNED_MODEL_PATH = './models/finetuned-legal-roberta'

# Training parameters
NUM_EPOCHS = 5
BATCH_SIZE = 8

# =============================================================================
# 1. LOAD THE BASE MODEL
# =============================================================================
print(f"🧠 Loading base model: {BASE_MODEL_NAME}...")
model = SentenceTransformer(BASE_MODEL_NAME)
print("✅ Base model loaded.")

# =============================================================================
# 2. PREPARE THE DATASET
# =============================================================================
print(f"📂 Loading and preparing dataset from: {TRAIN_DATASET_PATH}...")
try:
    df = pd.read_csv(TRAIN_DATASET_PATH)
except FileNotFoundError:
    print(f"❌ Error: Training dataset not found at '{TRAIN_DATASET_PATH}'.")
    print("   Please run 'prepare_dataset.py' first to generate it.")
    exit()

# Convert the dataset into a list of InputExample objects
train_examples = []
for index, row in df.iterrows():
    anchor = row['query']
    positive = row['positive_context']
    negative = row['negative_context']
    train_examples.append(InputExample(texts=[anchor, positive, negative]))

print(f"✅ Prepared {len(train_examples)} training examples.")

# Create a DataLoader for the training process
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)

# =============================================================================
# 3. DEFINE THE TRAINING LOSS FUNCTION
# =============================================================================
# MultipleNegativesRankingLoss is ideal for triplet data. It pushes the anchor
# and positive vectors closer while pushing the anchor and negative vectors apart.
train_loss = losses.MultipleNegativesRankingLoss(model)
print("✅ Loss function defined: MultipleNegativesRankingLoss")

# =============================================================================
# 4. RUN THE FINE-TUNING PROCESS
# =============================================================================
print("\n🚀 Starting the fine-tuning process...")
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=NUM_EPOCHS,
    warmup_steps=10,
    output_path=FINETUNED_MODEL_PATH,
    show_progress_bar=True
)
print(f"\n🎉 Fine-tuning complete. Model saved to: {FINETUNED_MODEL_PATH}")

