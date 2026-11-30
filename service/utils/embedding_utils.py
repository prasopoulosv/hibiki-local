from sentence_transformers import SentenceTransformer
import torch
import tiktoken
import logging
import numpy as np
# Initialize these as None, will be set by init_models
embedding_model = None
encoding = None
device = None

def init_models(embedding_model_name, rag_model_name, revision=None):
    """Initialize the models and tokenizer. revision pins the embedding model to one Hugging Face commit."""
    global embedding_model, encoding, device
    
    # The embedding model is small and fast on the CPU. Keeping it off the GPU leaves all
    # GPU memory to video generation, which needs nearly all of a 10 GB card.
    device = torch.device("cpu")
    embedding_model = SentenceTransformer(embedding_model_name, device="cpu", revision=revision)
    print(f"Using device: {device}")
    
    # Initialize tokenizer
    try:
        encoding = tiktoken.encoding_for_model(rag_model_name)
    except KeyError:
        encoding = tiktoken.get_encoding("o200k_base")

def get_embedding_dimensions():
    """Get the dimensions of the embedding model."""
    if embedding_model is None:
        raise RuntimeError("Models not initialized. Call init_models first.")
    return embedding_model.get_embedding_dimension()

def count_tokens(text):
    """Accurately count tokens in a text string using tiktoken."""
    if encoding is None:
        raise RuntimeError("Models not initialized. Call init_models first.")
    return len(encoding.encode(text))

def get_embedding(text):
    """Generate embedding for a text string using the SentenceTransformer model."""
    if embedding_model is None:
        raise RuntimeError("Models not initialized. Call init_models first.")
        
    try:
        # Generate embedding
        embedding = embedding_model.encode(text)
        return embedding.tolist()  # Convert numpy array to list for Qdrant
    except Exception as e:
        logging.exception("Error generating embedding")
        raise RuntimeError("Embedding generation failed") from e

def save_embedding(path, embedding):
    """Save the embedding to a numpy file."""
    np.save(path, embedding)    

def load_embedding(path):
    """Load the embedding from a numpy file."""
    embedding = np.load(path)
    return embedding.tolist()  # Convert numpy array to list for Qdrant

def estimate_max_tokens_from_chars(char_count: int) -> int:
    """
    Estimate maximum tokens based on character count using a conservative ratio.
    Uses 2 characters per token as a safe upper bound for all encoding types.
    
    Args:
        char_count: Number of characters in the text
        
    Returns:
        Estimated maximum number of tokens
    """
    # Conservative estimate: 2 chars per token
    # This is a safe upper bound for most tokenization schemes
    return (char_count // 2) + 1  # +1 to account for potential single-char tokens
