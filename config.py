"""
Configuration file for the USNA Embedding Model Pipeline
Educational Version for Undergraduate Operations Research Students

This file demonstrates important Python programming concepts:
1. Configuration Management: How to organize settings in one place
2. Path Handling: Using pathlib.Path for cross-platform file paths
3. Environment Variables: Reading system settings
4. Data Structures: Using dictionaries and lists for configuration
5. Constants: Defining values that don't change during program execution

Key Python Concepts Demonstrated:
- Path objects vs strings for file paths
- Dictionary comprehensions and nested data structures
- Environment variable access with os.environ
- Type hints and documentation
- Module-level constants (UPPERCASE variables)

This file contains all the configuration parameters used throughout the pipeline.
Each section is clearly documented to help users understand what each parameter does
and how to modify it for their specific use case.

The pipeline uses:
- Simple modules for educational purposes (pdf_ingestion_simple.py, chunking_simple.py, etc.)
- Ollama for local AI model inference (snowflake-arctic-embed2, gemma3:1b)
- Educational focus on Operations Research applications

"""

# Import statements with educational comments
import os  # Built-in module for operating system interface
           # We use this to read environment variables and system settings

from pathlib import Path  # Modern Python way to handle file paths
                          # Path objects are more reliable than strings
                          # They work the same on Windows, Mac, and Linux

# =============================================================================
# PROJECT PATHS AND DIRECTORIES
# =============================================================================

# Educational Note: Path Handling
# Path objects are better than strings for file paths because:
# 1. They handle different operating systems automatically (Windows uses \, Mac/Linux use /)
# 2. They provide useful methods like .exists(), .mkdir(), .parent
# 3. They can be combined using the / operator

# Base directory for the project
# __file__ is a special variable that contains the path to this Python file
# .parent gets the directory containing this file
BASE_DIR = Path(__file__).parent

# Directory to store input PDFs (matches your current structure)
# The / operator combines paths (works on all operating systems)
PDF_INPUT_DIR = BASE_DIR / "pdfSources"

# Directory to store processed data (chunks, embeddings, etc.)
# You can chain multiple / operations to create nested paths
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# Directory to store model checkpoints and results
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Directory to store evaluation results and visualizations
EVALUATION_DIR = BASE_DIR / "evaluation"

# Directory to store test files (matches your current structure)
TESTS_DIR = BASE_DIR / "tests"

# Educational Note: Directory Creation
# This loop creates all directories if they don't exist
# parents=True means create parent directories too
# exist_ok=True means don't error if directory already exists
for directory in [PDF_INPUT_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, EVALUATION_DIR, TESTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Educational Note: Environment Variables
# os.environ.get() reads system environment variables
# These are settings that can be configured outside of the code
# Example: export CUDA_VISIBLE_DEVICES=0 (in terminal) sets which GPU to use

# Ollama model configuration (matches your current setup)
# We use Ollama for local AI model inference instead of HuggingFace
EMBEDDING_MODEL_NAME = "snowflake-arctic-embed2:latest"  # Embedding model in Ollama
QUESTION_MODEL_NAME = "gemma3:1b"  # Question generation model in Ollama
OLLAMA_BASE_URL = "http://localhost:11434"  # Default Ollama URL

# Model cache directory (for any cached models)
MODEL_CACHE_DIR = MODELS_DIR / "ollama_cache"

# Educational Note: GPU Detection and Device Configuration
# We check for GPU availability using PyTorch's CUDA detection
# This is more reliable than just checking environment variables

def check_gpu_available():
    """Check if GPU is available for PyTorch operations."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False

def get_gpu_info():
    """Get GPU information if available."""
    try:
        import torch
        if torch.cuda.is_available():
            return {
                "name": torch.cuda.get_device_name(0),
                "memory_total": torch.cuda.get_device_properties(0).total_memory,
                "memory_allocated": torch.cuda.memory_allocated(0),
                "memory_cached": torch.cuda.memory_reserved(0),
                "cuda_version": torch.version.cuda
            }
        return None
    except ImportError:
        return None

def get_gpu_memory_info():
    """Get current GPU memory usage information."""
    try:
        import torch
        if torch.cuda.is_available():
            return {
                "allocated_mb": torch.cuda.memory_allocated(0) / 1024**2,
                "cached_mb": torch.cuda.memory_reserved(0) / 1024**2,
                "total_mb": torch.cuda.get_device_properties(0).total_memory / 1024**2,
                "free_mb": (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_reserved(0)) / 1024**2
            }
        return None
    except ImportError:
        return None

# Device configuration with proper GPU detection
DEVICE = "cuda" if check_gpu_available() else "cpu"

# Model device configuration (optimized for various hardware)
# Note: Ollama handles device management internally
DEVICE_TYPE = "cuda" if check_gpu_available() else "cpu"  # Use GPU if available
BATCH_SIZE = 8 if check_gpu_available() else 4  # Larger batch size for GPU

# =============================================================================
# PDF PROCESSING CONFIGURATION
# =============================================================================

# Educational Note: Dictionary Configuration
# Dictionaries are perfect for storing related configuration settings
# They use key-value pairs: "key": value
# Keys are strings, values can be any data type (bool, int, string, etc.)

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

# Fixed character length chunking (matches your simple chunking approach)
FIXED_CHUNKING = {
    "chunk_size": 512,        # Number of characters per chunk
    "chunk_overlap": 50,      # Number of overlapping characters between chunks
    "method": "fixed_length", # Chunking method name
}

# Semantic chunking configuration (matches your simple chunking approach)
SEMANTIC_CHUNKING = {
    "chunk_size": 1000,       # Target chunk size in characters
    "chunk_overlap": 100,     # Overlap in characters
    "separators": ["\n\n", "\n", ". ", " ", ""],  # Splitting separators in order of preference
    "min_chunk_size": 50,     # Minimum chunk size to avoid tiny fragments
    "method": "semantic",     # Chunking method name
}

# Recursive character splitting configuration (matches your simple chunking approach)
RECURSIVE_CHUNKING = {
    "chunk_size": 1000,       # Target chunk size in characters
    "chunk_overlap": 100,     # Overlap in characters
    "separators": ["\n\n", "\n", ". ", " ", ""],  # Hierarchical separators
    "min_chunk_size": 50,     # Minimum chunk size
    "method": "recursive",    # Chunking method name
}

# =============================================================================
# QUESTION GENERATION CONFIGURATION
# =============================================================================

# Question generation settings (matches your simple question generator)
QUESTION_GENERATION = {
    "questions_per_chunk": 3,  # Number of questions to generate per chunk
    "max_question_length": 100,  # Maximum length of generated questions
    "temperature": 0.7,        # Sampling temperature for question generation
    "max_tokens": 200,         # Maximum tokens for question generation
    "model_name": "gemma3:1b", # Ollama model for question generation
    "prompt_template": """Generate exactly 3 questions that can be answered by the following text. 
Make the questions diverse and cover different aspects of the content. 
Questions should be clear, specific, and answerable from the text.

Text: {chunk}

Questions:""",
}

# =============================================================================
# DATASET BUILDING CONFIGURATION
# =============================================================================

# Dataset building settings (matches your SimpleDatasetBuilder)
DATASET_BUILDING = {
    "output_dir": PROCESSED_DATA_DIR,  # Directory to save datasets
    "max_negatives_per_positive": 3,   # Maximum negative examples per positive
    "include_metadata": True,          # Include metadata in datasets
    "save_formats": ["json", "csv"],   # Formats to save datasets
}

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================

# Dataset analysis configuration (for educational purposes)
DATASET_ANALYSIS = {
    "show_sample_data": True,     # Show sample data in output
    "max_sample_rows": 3,         # Maximum number of sample rows to display
    "include_statistics": True,   # Include dataset statistics
    "random_seed": 42,            # Random seed for reproducible results
}

# =============================================================================
# TESTING CONFIGURATION
# =============================================================================

# Testing configuration (matches your tests directory)
TESTING_CONFIG = {
    "test_data_dir": TESTS_DIR,           # Directory containing test files
    "test_pdf_file": "sample.pdf",        # Sample PDF file for testing
    "test_chunk_size": 100,               # Small chunk size for testing
    "test_questions_count": 2,            # Number of questions to generate for testing
    "verbose_output": True,               # Show detailed test output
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

# Output file naming patterns (matches your current structure)
OUTPUT_PATTERNS = {
    "chunks_file": "chunks_{method}_{timestamp}.json",
    "embeddings_file": "embeddings_{method}_{timestamp}.json",
    "questions_file": "questions_{method}_{timestamp}.json",
    "dataset_file": "dataset_{format}_{timestamp}.json",
    "query_passage_file": "query_passage_dataset_{timestamp}.csv",
    "triplet_file": "triplet_dataset_{timestamp}.json",
}

# =============================================================================
# HARDWARE OPTIMIZATION
# =============================================================================

# Memory optimization settings (for educational use)
MEMORY_CONFIG = {
    "max_memory_usage": 0.8,  # Maximum memory usage (conservative for educational use)
    "batch_size_limit": 4,    # Maximum batch size for processing
    "enable_caching": True,   # Enable result caching
}

# Processing optimization
PROCESSING_CONFIG = {
    "max_concurrent_requests": 2,  # Maximum concurrent Ollama requests
    "request_timeout": 30,         # Timeout for Ollama requests in seconds
    "retry_attempts": 3,           # Number of retry attempts for failed requests
}

# =============================================================================
# VALIDATION AND ERROR HANDLING
# =============================================================================

# Input validation settings (for educational use)
VALIDATION_CONFIG = {
    "min_pdf_size": 1024,     # Minimum PDF file size in bytes
    "max_pdf_size": 50 * 1024 * 1024,   # Maximum PDF file size (50MB for educational use)
    "allowed_pdf_extensions": [".pdf"],  # Allowed PDF file extensions
    "min_chunk_length": 10,   # Minimum chunk length in characters
    "max_chunk_length": 5000, # Maximum chunk length in characters (smaller for educational use)
    "min_questions_per_chunk": 1,  # Minimum questions to generate per chunk
    "max_questions_per_chunk": 5,  # Maximum questions to generate per chunk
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
    
    # Check if Ollama model names are valid
    if not EMBEDDING_MODEL_NAME:
        errors.append("Embedding model name is not specified")
    
    if not QUESTION_MODEL_NAME:
        errors.append("Question generation model name is not specified")
    
    # Check if batch size is reasonable
    if BATCH_SIZE <= 0:
        errors.append("Batch size must be positive")
    
    # Check if chunk sizes are reasonable
    if FIXED_CHUNKING["chunk_size"] <= 0:
        errors.append("Fixed chunking size must be positive")
    
    # Check if Ollama URL is valid
    if not OLLAMA_BASE_URL.startswith("http"):
        errors.append("Ollama base URL must be a valid HTTP URL")
    
    if errors:
        raise ValueError(f"Configuration validation failed: {'; '.join(errors)}")
    
    return True

# Validate configuration on import
if __name__ == "__main__":
    validate_config()
    print("Configuration validation passed!")
