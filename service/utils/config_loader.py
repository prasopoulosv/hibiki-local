import os
import yaml

from core.local_access import chat_page_origins


def launcher_port(name, configured):
    """Hibiki's launcher moves a port another program holds and says so in
    HIBIKI_<NAME>_PORT; without it, the config file decides."""
    return int(os.getenv(f"HIBIKI_{name}_PORT") or configured)

def get_project_root():
    """Get the absolute path to the project root directory."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(current_dir)  # Only go up one level to reach service/

def load_config(path="config/config.yaml"):
    """Load configuration from YAML file using absolute path."""
    project_root = get_project_root()
    config_path = os.path.join(project_root, path)
    
    print("Current Working Directory:", os.getcwd())
    print("Loading config from:", config_path)
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")
    
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def resolve_config(config_dict):
    cfg = {}

    # Embeddings    
    cfg["EMBEDDING_MODEL"] = os.getenv("HIBIKI_EMBEDDING_MODEL") or config_dict["embedding"]["name"]
    # A model chosen by hand loads as given; the usual one at the version the databases were built with.
    cfg["EMBEDDING_REVISION"] = None if os.getenv("HIBIKI_EMBEDDING_MODEL") else config_dict["embedding"]["revision"]

    # Model
    cfg["LLM_MODEL"] = config_dict["model"]["name"]
    cfg["MODEL_REASONING"] = bool(config_dict["model"].get("reasoning", False))
    cfg["TEMPERATURE"] = config_dict["model"]["temperature"]
    cfg["MAX_TOKENS"] = config_dict["model"]["max_tokens"]
    cfg["API_KEY"] = config_dict["model"]["api_key"] or os.getenv(config_dict["model"]["api_key_ENV_var"]) # Config file or ENV variable. Priority to config file.

    # DB 1
    cfg["DOCS_DB_MAX_CHARACTERS_PER_ENTRY"] = config_dict["docs_db"]["max_characters_per_entry"] 
    
    # Handle top_k value - if it's "none" or None, use all candidates (uncapped)
    top_k = config_dict["docs_db"].get("top_k")
    if top_k is None or str(top_k).lower() == "none":
        cfg["DOCS_DB_TOP_K"] = None  # uncapped — let the score threshold filter
    else:
        cfg["DOCS_DB_TOP_K"] = int(top_k)

    # Handle minimum similarity score threshold
    min_score = config_dict["docs_db"].get("min_score")
    if min_score is not None:
        cfg["DOCS_DB_MIN_SCORE"] = float(min_score)
    else:
        cfg["DOCS_DB_MIN_SCORE"] = None  # no score filtering

    # Gallery DB
    cfg["GALLERY_DB_TOP_K"] = config_dict["gallery_db"]["top_k"]
    cfg["GALLERY_DB_SCORE_THRESHOLD"] = config_dict["gallery_db"]["gallery_similarity_threshold"]

    # Service DB
    cfg["SERVICE_DB_ANSWER_SIMILARITY_THRESHOLD"] = config_dict["service_db"]["service_db_answer_similarity_threshold"]  
    cfg["SERVICE_DB_QUESTION_SIMILARITY_THRESHOLD"] = config_dict["service_db"]["service_db_question_similarity_threshold"]

    # Only the chat page may call the answer service from a browser (core/local_access.py).
    cfg["CHAT_PAGE_ORIGINS"] = chat_page_origins(launcher_port("CLIENT", config_dict["chat_page"]["port"]))

    # Where Generation sends finished videos back; only Hibiki's own parts may call it.
    cfg["API_GENERATION_PORT"] = launcher_port("SERVICE_GENERATION", config_dict["api_generation"]["port"])
    cfg["API_GENERATION_HOST"] = config_dict["api_generation"]["host"]

    # Local generation worker API
    generation_pipeline = config_dict["generation_pipeline"]
    cfg["GENERATION_PIPELINE_URL"] = generation_pipeline["url"].rstrip("/")
    if os.getenv("HIBIKI_GENERATION_PORT"):
        cfg["GENERATION_PIPELINE_URL"] = f"http://127.0.0.1:{launcher_port('GENERATION', 0)}"

    # CORS client
    cfg["API_CLIENT_PORT"] = launcher_port("SERVICE", config_dict["api_client"]["port"])
    cfg["API_CLIENT_HOST"] = config_dict["api_client"]["host"]

    # Persona Generation
    cfg["MIN_CHUNKS"] = config_dict["persona_generation"]["min_chunks_for_gen"]
    cfg["MIN_TOTAL_TOKENS"] = config_dict["persona_generation"]["min_total_tokens_for_gen"]
    cfg["PG_MODEL"] = config_dict["persona_generation"]["model"]
    cfg["PG_MAX_TOKENS"] = config_dict["persona_generation"].get("max_tokens", cfg["MAX_TOKENS"])
    style = config_dict["persona_generation"].get("style") or {}
    cfg["PG_STYLE"] = style
    # ner_model now lives under style; the old top-level key still works.
    cfg["PG_NER_MODEL"] = style.get("ner_model", config_dict["persona_generation"].get("ner_model", "en_core_web_sm"))

    # Persona Setup
    cfg["PERSONA_NAME"] = os.getenv("HIBIKI_PERSONA") or config_dict["persona_setup"]["persona_name"]

    return cfg
