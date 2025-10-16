"""
Configuration file for the EmbeddingGemma PDF Embedding & Fine-tuning Pipeline

This file contains all the configuration parameters used throughout the pipeline.
Each section is clearly documented to help users understand what each parameter does
and how to modify it for their specific use case.

Author: AI Assistant
Date: 2024
"""

import os
from pathlib import Path

# =============================================================================
# PROJECT PATHS AND DIRECTORIES
# =============================================================================

# Base directory for the project
BASE_DIR = Path(__file__).parent

# Directory to store input PDFs
PDF_INPUT_DIR = BASE_DIR / "pdfSources"

# Directory to store processed data (chunks, embeddings, etc.)
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# Directory to store model checkpoints and results
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Directory to store evaluation results and visualizations
EVALUATION_DIR = BASE_DIR / "evaluation"

# Create directories if they don't exist
for directory in [PDF_INPUT_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, EVALUATION_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# EmbeddingGemma model configuration
EMBEDDING_MODEL_NAME = "google/embeddinggemma-300m"  # Latest 300M parameter model
EMBEDDING_MODEL_CACHE_DIR = MODELS_DIR / "embeddinggemma_cache"

# Gemma3:1b model for question generation (via Ollama)
QUESTION_MODEL_NAME = "gemma3:1b"  # Model name in Ollama
OLLAMA_BASE_URL = "http://localhost:11434"  # Default Ollama URL

# Model device configuration (optimized for RTX 4090)
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
TORCH_DTYPE = "float16"  # Use half precision for memory efficiency
BATCH_SIZE = 16  # Batch size for embedding generation (adjust based on VRAM)

# =============================================================================
# PDF PROCESSING CONFIGURATION
# =============================================================================

# PDF text extraction settings
PDF_EXTRACTION_SETTINGS = {
    "extract_images": False,  # Set to True if you need image text extraction
    "extract_tables": True,   # Extract text from tables
    "preserve_layout": True,  # Try to preserve document layout
    "clean_text": True,       # Clean extracted text (remove extra whitespace, etc.)
}

# =============================================================================
# CHUNKING CONFIGURATION
# =============================================================================

# Fixed token/character length chunking
FIXED_CHUNKING = {
    "chunk_size": 512,        # Number of tokens per chunk
    "chunk_overlap": 50,      # Number of overlapping tokens between chunks
    "tokenizer_name": "google/embeddinggemma-300m",  # Tokenizer for counting tokens
}

# Semantic chunking configuration
SEMANTIC_CHUNKING = {
    "chunk_size": 1000,       # Target chunk size in characters
    "chunk_overlap": 100,     # Overlap in characters
    "separators": ["\n\n", "\n", ". ", " ", ""],  # Splitting separators in order of preference
    "min_chunk_size": 50,     # Minimum chunk size to avoid tiny fragments
}

# Recursive character splitting configuration
RECURSIVE_CHUNKING = {
    "chunk_size": 1000,       # Target chunk size in characters
    "chunk_overlap": 100,     # Overlap in characters
    "separators": ["\n\n", "\n", ". ", " ", ""],  # Hierarchical separators
    "min_chunk_size": 50,     # Minimum chunk size
}

# =============================================================================
# QUESTION GENERATION CONFIGURATION
# =============================================================================

# Question generation settings
QUESTION_GENERATION = {
    "questions_per_chunk": 3,  # Number of questions to generate per chunk
    "max_question_length": 100,  # Maximum length of generated questions
    "temperature": 0.7,        # Sampling temperature for question generation
    "max_tokens": 200,         # Maximum tokens for question generation
    "prompt_template": """Generate exactly 3 questions that can be answered by the following text. 
Make the questions diverse and cover different aspects of the content. 
Questions should be clear, specific, and answerable from the text.

Text: {chunk}

Questions:""",
}

# =============================================================================
# FINE-TUNING CONFIGURATION
# =============================================================================

# LoRA fine-tuning configuration
LORA_CONFIG = {
    "r": 16,                  # Rank of adaptation (higher = more parameters)
    "lora_alpha": 32,         # LoRA scaling parameter
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],  # Modules to adapt
    "lora_dropout": 0.1,      # Dropout rate for LoRA layers
    "bias": "none",           # Bias type for LoRA
    "task_type": "FEATURE_EXTRACTION",  # Task type for PEFT
}

# PEFT configuration (for multiple adapter methods)
PEFT_CONFIG = {
    "prefix_tuning": {
        "num_virtual_tokens": 10,  # Number of virtual tokens for prefix tuning
        "encoder_hidden_size": 768,  # Hidden size of the encoder
    },
    "prompt_tuning": {
        "num_virtual_tokens": 10,  # Number of virtual tokens for prompt tuning
    },
    "ia3": {
        "target_modules": ["q_proj", "k_proj", "v_proj"],  # Modules for IA3
        "feedforward_modules": ["mlp"],  # Feedforward modules for IA3
    },
}

# Full fine-tuning configuration
FULL_FINETUNE_CONFIG = {
    "learning_rate": 2e-5,    # Learning rate for full fine-tuning
    "weight_decay": 0.01,     # Weight decay for regularization
    "gradient_accumulation_steps": 4,  # Gradient accumulation for memory efficiency
    "gradient_checkpointing": True,    # Enable gradient checkpointing
    "dataloader_pin_memory": True,     # Pin memory for faster data loading
}

# Common training configuration (shared across all methods)
TRAINING_CONFIG = {
    "num_epochs": 3,          # Number of training epochs
    "warmup_steps": 100,      # Number of warmup steps
    "logging_steps": 10,      # Log training metrics every N steps
    "save_steps": 500,        # Save checkpoint every N steps
    "eval_steps": 100,        # Evaluate every N steps
    "save_total_limit": 3,    # Maximum number of checkpoints to keep
    "load_best_model_at_end": True,  # Load best model at end of training
    "metric_for_best_model": "eval_loss",  # Metric to use for best model selection
    "greater_is_better": False,  # Whether higher metric is better
    "early_stopping_patience": 3,  # Early stopping patience
    "early_stopping_threshold": 0.001,  # Early stopping threshold
}

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================

# Dataset splitting configuration
DATASET_CONFIG = {
    "train_split": 0.8,       # 80% for training
    "val_split": 0.2,         # 20% for validation
    "test_split": 0.0,        # 0% for testing (using validation as test)
    "random_seed": 42,        # Random seed for reproducible splits
    "shuffle": True,          # Shuffle data before splitting
}

# Negative sampling configuration (for triplet format)
NEGATIVE_SAMPLING = {
    "num_negatives_per_positive": 1,  # Number of negative samples per positive
    "hard_negative_mining": True,     # Use hard negative mining
    "negative_sampling_strategy": "random",  # Strategy: "random", "hard", "mixed"
}

# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================

# Retrieval evaluation metrics
RETRIEVAL_METRICS = {
    "k_values": [1, 5, 10, 20],  # K values for Recall@K and NDCG@K
    "similarity_threshold": 0.5,  # Threshold for binary relevance
    "num_queries_for_eval": 100,  # Number of queries to use for evaluation
}

# Embedding quality evaluation
EMBEDDING_QUALITY = {
    "visualization_methods": ["tsne", "umap"],  # Methods for embedding visualization
    "n_components": 2,        # Number of components for dimensionality reduction
    "perplexity": 30,         # Perplexity for t-SNE
    "n_neighbors": 15,        # Number of neighbors for UMAP
    "min_dist": 0.1,          # Minimum distance for UMAP
}

# =============================================================================
# LOGGING AND OUTPUT CONFIGURATION
# =============================================================================

# Logging configuration
LOGGING_CONFIG = {
    "level": "INFO",          # Logging level (DEBUG, INFO, WARNING, ERROR)
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_file": RESULTS_DIR / "pipeline.log",
    "console_output": True,   # Print logs to console
}

# Output file naming patterns
OUTPUT_PATTERNS = {
    "chunks_file": "chunks_{method}_{timestamp}.json",
    "embeddings_file": "embeddings_{method}_{timestamp}.h5",
    "questions_file": "questions_{method}_{timestamp}.json",
    "dataset_file": "dataset_{format}_{timestamp}.json",
    "model_checkpoint": "checkpoint_{method}_{epoch}_{timestamp}",
    "evaluation_results": "evaluation_{method}_{timestamp}.json",
}

# =============================================================================
# HARDWARE OPTIMIZATION (RTX 4090 specific)
# =============================================================================

# Memory optimization settings
MEMORY_CONFIG = {
    "max_memory_usage": 0.9,  # Maximum GPU memory usage (90% of 24GB)
    "empty_cache_frequency": 100,  # Clear cache every N steps
    "mixed_precision": True,  # Use mixed precision training
    "compile_model": False,   # Use torch.compile (experimental)
}

# Data loading optimization
DATA_LOADING_CONFIG = {
    "num_workers": 4,         # Number of data loading workers
    "prefetch_factor": 2,     # Prefetch factor for data loading
    "persistent_workers": True,  # Keep workers alive between epochs
}

# =============================================================================
# VALIDATION AND ERROR HANDLING
# =============================================================================

# Input validation settings
VALIDATION_CONFIG = {
    "min_pdf_size": 1024,     # Minimum PDF file size in bytes
    "max_pdf_size": 100 * 1024 * 1024,  # Maximum PDF file size (100MB)
    "allowed_pdf_extensions": [".pdf"],  # Allowed PDF file extensions
    "min_chunk_length": 10,   # Minimum chunk length in characters
    "max_chunk_length": 10000,  # Maximum chunk length in characters
}

# Error handling configuration
ERROR_HANDLING = {
    "retry_attempts": 3,      # Number of retry attempts for failed operations
    "retry_delay": 1.0,       # Delay between retry attempts in seconds
    "continue_on_error": True,  # Continue processing if individual items fail
    "log_errors": True,       # Log all errors to file
}

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_timestamp():
    """Get current timestamp in a readable format for file naming."""
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def validate_config():
    """Validate the configuration parameters."""
    errors = []
    
    # Check if required directories exist
    if not PDF_INPUT_DIR.exists():
        errors.append(f"PDF input directory does not exist: {PDF_INPUT_DIR}")
    
    # Check if model names are valid
    if not EMBEDDING_MODEL_NAME:
        errors.append("Embedding model name is not specified")
    
    # Check if batch size is reasonable
    if BATCH_SIZE <= 0:
        errors.append("Batch size must be positive")
    
    # Check if chunk sizes are reasonable
    if FIXED_CHUNKING["chunk_size"] <= 0:
        errors.append("Fixed chunking size must be positive")
    
    if errors:
        raise ValueError(f"Configuration validation failed: {'; '.join(errors)}")
    
    return True

# Validate configuration on import
if __name__ == "__main__":
    validate_config()
    print("Configuration validation passed!")
