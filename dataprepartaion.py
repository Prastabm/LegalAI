"""
LegalAidAi - Dataset Preparation Script
---------------------------------------
- Reads a JSON file of question-answer pairs.
- Automatically generates negative samples for each pair.
- Creates a 'triplet' CSV file (query, positive, negative) required for fine-tuning.
"""
import json
import pandas as pd
import random

# --- Configuration ---
INPUT_JSON_PATH = '/Users/prastabmukhopadhyay/PycharmProjects/LegalAidAi/legal_texts/constitution_qa.json'
OUTPUT_CSV_PATH = '/Users/prastabmukhopadhyay/PycharmProjects/LegalAidAi/legal_texts/legal_triplets.csv'

def create_triplets_from_json(json_path: str, csv_path: str):
    """
    Loads question-answer pairs from a JSON file and creates a CSV file
    with anchor, positive, and negative triplets.
    """
    print(f"📂 Reading data from '{json_path}'...")
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ Error: Input file not found at '{json_path}'.")
        print("   Please create the file with your question-answer pairs.")
        return
    except json.JSONDecodeError:
        print(f"❌ Error: The file '{json_path}' is not a valid JSON file.")
        return

    if not isinstance(data, list) or len(data) < 2:
        print("❌ Error: JSON must be a list of at least two question-answer objects.")
        return

    print(f"✅ Found {len(data)} question-answer pairs.")

    triplets = []
    all_answers = [item['answer'] for item in data]

    for i, item in enumerate(data):
        anchor = item['question']
        positive = item['answer']

        # Select a random negative answer from the dataset, ensuring it's not the same as the positive one.
        possible_negatives = all_answers[:i] + all_answers[i+1:]
        negative = random.choice(possible_negatives)

        triplets.append({
            'query': anchor,
            'positive_context': positive,
            'negative_context': negative
        })

    # Convert to a pandas DataFrame and save as CSV
    df = pd.DataFrame(triplets)
    df.to_csv(csv_path, index=False)
    print(f"\n🎉 Successfully created training dataset with {len(df)} triplets.")
    print(f"   Saved to '{csv_path}'.")

if __name__ == '__main__':
    create_triplets_from_json(INPUT_JSON_PATH, OUTPUT_CSV_PATH)
