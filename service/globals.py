from utils.config_loader import load_config, resolve_config
from utils.embedding_utils import init_models, get_embedding_dimensions
import os

# === Configuration ===
config = resolve_config(load_config())

# Initialize models
init_models(config["EMBEDDING_MODEL"], config["LLM_MODEL"], revision=config["EMBEDDING_REVISION"])

# Export these variables for other modules to use

# Embeddings
EMBEDDING_MODEL = config["EMBEDDING_MODEL"]
EMBEDDING_DIM = get_embedding_dimensions()

# Model
LLM_MODEL = config["LLM_MODEL"]
MODEL_REASONING = config["MODEL_REASONING"]
TEMPERATURE = config["TEMPERATURE"]
MAX_TOKENS = config["MAX_TOKENS"]
API_KEY = config["API_KEY"]

# Docs DB
DOCS_DB_TOP_K = config["DOCS_DB_TOP_K"]
DOCS_DB_MIN_SCORE = config.get("DOCS_DB_MIN_SCORE")
DOCS_DB_MAX_CHARACTERS_PER_ENTRY = config["DOCS_DB_MAX_CHARACTERS_PER_ENTRY"]

# Gallery DB
GALLERY_DB_TOP_K = config["GALLERY_DB_TOP_K"]
GALLERY_DB_SCORE_THRESHOLD = config["GALLERY_DB_SCORE_THRESHOLD"]

# Service DB
SERVICE_DB_ANSWER_SIMILARITY_THRESHOLD = config["SERVICE_DB_ANSWER_SIMILARITY_THRESHOLD"]
SERVICE_DB_QUESTION_SIMILARITY_THRESHOLD = config["SERVICE_DB_QUESTION_SIMILARITY_THRESHOLD"]

# Persona Generation
PG_MIN_CHUNKS = config["MIN_CHUNKS"]
PG_MIN_TOTAL_TOKENS = config["MIN_TOTAL_TOKENS"]
PG_MODEL = config["PG_MODEL"]
PG_MAX_TOKENS = config["PG_MAX_TOKENS"]
PG_NER_MODEL = config["PG_NER_MODEL"]
PG_STYLE = config["PG_STYLE"]

# Persona Setup
PERSONA_NAME = config["PERSONA_NAME"]

# The chat page's addresses, the only website allowed to call the answer service
CHAT_PAGE_ORIGINS = config["CHAT_PAGE_ORIGINS"]

# Generation pipeline
API_GENERATION_PORT = config["API_GENERATION_PORT"]
API_GENERATION_HOST = config["API_GENERATION_HOST"]
GENERATION_PIPELINE_URL = config["GENERATION_PIPELINE_URL"]

# CORS client
API_CLIENT_PORT = config["API_CLIENT_PORT"]
API_CLIENT_HOST = config["API_CLIENT_HOST"]
