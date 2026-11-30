import sys, os, logging
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

import numpy as np
from scipy.spatial.distance import cosine
from sentence_transformers import SentenceTransformer
import torch
import globals

# Load embedding model once. It stays on the CPU: every process that imports this module
# (API, engine, each job) would otherwise hold ~320 MB of GPU memory that the voice and
# lip-sync steps need on a 10 GB card.
device = torch.device("cpu")
# The same model version as the Service (service/config/config.yaml), so answers compare.
embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
print(torch.__version__)
print(torch.cuda.is_available())
print(f"Using device: {device}")


# === Utility Functions ===

def load_embedding_from_file(file_path):
    """
    Load the embedding from a .npy file.
    Expects the file to be a numpy array saved using np.save().
    """
    try:
        if file_path.endswith(".npy"):
            embedding = np.load(file_path)
            return embedding
        else:
            print("File extension not supported. Please provide a .npy file.")
            return None
    except Exception as e:
        print(f"2222Error loading embedding from {file_path}: {e}")
        return None


def calculate_similarity(file1, file2):
    """
    Calculate cosine similarity between two embeddings.
    """
    embedding1 = load_embedding_from_file(file1)
    embedding2 = load_embedding_from_file(file2)

    if embedding1 is None or embedding2 is None:
        return 0.0
    try:
        similarity = 1 - cosine(embedding1, embedding2)
        print(f"Similarity between files '{file1}' and '{file2}': {similarity:.4f}")
        return similarity >= globals.SERVICE_DB_SIMILARITY_THRESHOLD 

    except Exception as e:
        print(f"Error calculating similarity: {e}")
        return 0.0

def generate_embeddings_from_text(input_path, output_path):
    try:
        # Read the input text file
        with open(input_path, "r", encoding="utf-8") as file:
            text = file.read().strip()
            if not text:
                logging.error(f"The input file '{input_path}' is empty.")
                return

        # Generate embeddings using SentenceTransformer
        embeddings = embedding_model.encode(text)

        # Check if output directory exists, if specified
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # Save the embeddings as a NumPy array (.npy) file
        np.save(output_path, embeddings)
        logging.info(f"Embeddings saved to '{output_path}'")

    except Exception as e:
        logging.error(f"Error generating embeddings from '{input_path}': {e}")
