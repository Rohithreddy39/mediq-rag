"""
MediQ Configuration
===================
Single source of truth for all project settings.

PATH FIX: PROJECT_ROOT uses parent.parent because:
  config.py lives at:    mediq_project/mediq/config.py
  parent =               mediq_project/mediq/
  parent.parent =        mediq_project/          ← THIS is the project root
  So data/ resolves to:  mediq_project/data/     ← CORRECT
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Project paths ---
# parent.parent goes from mediq/config.py → mediq/ → mediq_project/
PROJECT_ROOT = Path(__file__).parent.parent
RAW_PDF_DIR = PROJECT_ROOT / "data" / "raw_pdfs"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# --- Chunking ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 400))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
SEPARATORS = ["\n\n", "\n", ". ", " "]

# --- Embeddings ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSION = 1536
EMBEDDING_BATCH_SIZE = 100
