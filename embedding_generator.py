"""
Embedding Generator Module for EmbeddingGemma Pipeline

This module handles the generation of embeddings from text chunks using the
EmbeddingGemma:300m model. It provides efficient batch processing, memory
optimization for RTX 4090, and comprehensive error handling.

Key Features:
- EmbeddingGemma:300m model integration
- Batch processing for efficiency
- Memory optimization with mixed precision
- Progress tracking and logging
- Embedding storage and retrieval
- GPU memory management

Author: AI Assistant
Date: 2024
"""

import os
import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple
from dataclasses import dataclass, asdict
import warnings

import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer, AutoModel, AutoConfig
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
import h5py

from config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_MODEL_CACHE_DIR,
    DEVICE,
    TORCH_DTYPE,
    BATCH_SIZE,
    PROCESSED_DATA_DIR,
    MEMORY_CONFIG,
    VALIDATION_CONFIG,
    ERROR_HANDLING
)

# Set up logging
logger = logging.getLogger(__name__)

# Set up rich console for better output formatting
console = Console()

# Suppress transformers warnings
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")


@dataclass
class EmbeddingResult:
    """
    Result of embedding generation containing embeddings and metadata.
    
    Attributes:
        embeddings (List[np.ndarray]): List of embedding vectors
        metadata (List[Dict[str, Any]]): Metadata for each embedding
        model_name (str): Name of the model used
        embedding_dimension (int): Dimension of the embeddings
        total_embeddings (int): Total number of embeddings generated
        processing_time (float): Time taken for processing in seconds
        memory_usage (Dict[str, float]): Memory usage statistics
    """
    embeddings: List[np.ndarray]
    metadata: List[Dict[str, Any]]
    model_name: str
    embedding_dimension: int
    total_embeddings: int
    processing_time: float
    memory_usage: Dict[str, float]


class EmbeddingGenerator:
    """
    A comprehensive embedding generator that uses EmbeddingGemma:300m to create
    high-quality embeddings from text chunks.
    
    This class provides methods to:
    1. Load and initialize the EmbeddingGemma model
    2. Generate embeddings from text chunks in batches
    3. Optimize memory usage for RTX 4090
    4. Store and retrieve embeddings efficiently
    5. Handle various text formats and edge cases
    """
    
    def __init__(
        self,
        model_name: str = None,
        device: str = None,
        torch_dtype: str = None,
        batch_size: int = None,
        cache_dir: Optional[Path] = None
    ):
        """
        Initialize the embedding generator.
        
        Args:
            model_name (str, optional): Name of the embedding model.
                Defaults to value from config.
            device (str, optional): Device to use for computation.
                Defaults to value from config.
            torch_dtype (str, optional): PyTorch data type.
                Defaults to value from config.
            batch_size (int, optional): Batch size for processing.
                Defaults to value from config.
            cache_dir (Optional[Path], optional): Directory to cache model files.
                Defaults to value from config.
        """
        self.model_name = model_name or EMBEDDING_MODEL_NAME
        self.device = device or DEVICE
        self.torch_dtype = getattr(torch, torch_dtype or TORCH_DTYPE)
        self.batch_size = batch_size or BATCH_SIZE
        self.cache_dir = cache_dir or EMBEDDING_MODEL_CACHE_DIR
        
        # Initialize model components
        self.tokenizer = None
        self.model = None
        self.embedding_dimension = None
        
        # Memory management
        self.max_memory_usage = MEMORY_CONFIG["max_memory_usage"]
        self.empty_cache_frequency = MEMORY_CONFIG["empty_cache_frequency"]
        
        # Processing statistics
        self.total_processed = 0
        self.total_time = 0.0
        
        logger.info(f"Initialized EmbeddingGenerator with model: {self.model_name}")
        logger.info(f"Device: {self.device}, Batch size: {self.batch_size}, Dtype: {self.torch_dtype}")
    
    def load_model(self) -> None:
        """
        Load the EmbeddingGemma model and tokenizer.
        
        This method loads the model from Hugging Face Hub, handles caching,
        and optimizes the model for the target device.
        
        Raises:
            Exception: If model loading fails
        """
        try:
            logger.info(f"Loading EmbeddingGemma model: {self.model_name}")
            
            # Create cache directory if it doesn't exist
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            
            # Load tokenizer
            console.print("🔤 Loading tokenizer...", style="blue")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=str(self.cache_dir),
                trust_remote_code=True
            )
            
            # Load model configuration
            config = AutoConfig.from_pretrained(
                self.model_name,
                cache_dir=str(self.cache_dir),
                trust_remote_code=True
            )
            
            # Load model
            console.print("🧠 Loading EmbeddingGemma model...", style="blue")
            self.model = AutoModel.from_pretrained(
                self.model_name,
                config=config,
                cache_dir=str(self.cache_dir),
                torch_dtype=self.torch_dtype,
                trust_remote_code=True
            )
            
            # Move model to device
            self.model = self.model.to(self.device)
            
            # Set model to evaluation mode
            self.model.eval()
            
            # Get embedding dimension
            self.embedding_dimension = self.model.config.hidden_size
            
            # Enable mixed precision if using CUDA
            if self.device == "cuda":
                self.model = self.model.half()  # Use half precision for memory efficiency
            
            logger.info(f"Model loaded successfully. Embedding dimension: {self.embedding_dimension}")
            console.print(f"✅ Model loaded successfully! Embedding dimension: {self.embedding_dimension}", style="green")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            console.print(f"❌ Failed to load model: {str(e)}", style="red")
            raise
    
    def _validate_input(self, texts: List[str]) -> None:
        """
        Validate input texts for embedding generation.
        
        Args:
            texts (List[str]): List of texts to validate
            
        Raises:
            ValueError: If texts are invalid
        """
        if not isinstance(texts, list):
            raise ValueError("Texts must be a list")
        
        if not texts:
            raise ValueError("Texts list cannot be empty")
        
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValueError(f"Text at index {i} must be a string")
            
            if not text.strip():
                raise ValueError(f"Text at index {i} cannot be empty or only whitespace")
            
            if len(text) < VALIDATION_CONFIG["min_chunk_length"]:
                raise ValueError(f"Text at index {i} too short: {len(text)} characters")
            
            if len(text) > VALIDATION_CONFIG["max_chunk_length"]:
                raise ValueError(f"Text at index {i} too long: {len(text)} characters")
    
    def _tokenize_batch(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """
        Tokenize a batch of texts.
        
        Args:
            texts (List[str]): List of texts to tokenize
            
        Returns:
            Dict[str, torch.Tensor]: Tokenized inputs
        """
        # Tokenize with padding and truncation
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,  # EmbeddingGemma max length
            return_tensors="pt"
        )
        
        # Move to device
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        
        return inputs
    
    def _generate_embeddings_batch(self, inputs: Dict[str, torch.Tensor]) -> np.ndarray:
        """
        Generate embeddings for a batch of tokenized inputs.
        
        Args:
            inputs (Dict[str, torch.Tensor]): Tokenized inputs
            
        Returns:
            np.ndarray: Generated embeddings
        """
        with torch.no_grad():
            # Forward pass
            outputs = self.model(**inputs)
            
            # Extract embeddings (use mean pooling of last hidden states)
            # This is a common approach for sentence embeddings
            attention_mask = inputs['attention_mask']
            last_hidden_states = outputs.last_hidden_state
            
            # Mean pooling with attention mask
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()
            sum_embeddings = torch.sum(last_hidden_states * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            embeddings = sum_embeddings / sum_mask
            
            # Convert to numpy and normalize
            embeddings = embeddings.cpu().numpy()
            embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
            
            return embeddings
    
    def _manage_memory(self, step_count: int) -> None:
        """
        Manage GPU memory usage.
        
        Args:
            step_count (int): Current step count
        """
        if self.device == "cuda" and step_count % self.empty_cache_frequency == 0:
            torch.cuda.empty_cache()
            
            # Check memory usage
            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated() / 1e9
                memory_reserved = torch.cuda.memory_reserved() / 1e9
                
                if memory_allocated > self.max_memory_usage * 24:  # 24GB for RTX 4090
                    logger.warning(f"High memory usage: {memory_allocated:.2f}GB allocated, {memory_reserved:.2f}GB reserved")
    
    def generate_embeddings(
        self,
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        show_progress: bool = True
    ) -> EmbeddingResult:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts (List[str]): List of texts to embed
            metadata (Optional[List[Dict[str, Any]]]): Metadata for each text
            show_progress (bool): Whether to show progress bar
            
        Returns:
            EmbeddingResult: Result containing embeddings and metadata
            
        Raises:
            RuntimeError: If model is not loaded
            ValueError: If inputs are invalid
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Validate inputs
        self._validate_input(texts)
        
        # Initialize metadata if not provided
        if metadata is None:
            metadata = [{"text_index": i, "text": text} for i, text in enumerate(texts)]
        
        if len(metadata) != len(texts):
            raise ValueError("Metadata length must match texts length")
        
        logger.info(f"Generating embeddings for {len(texts)} texts")
        start_time = time.time()
        
        all_embeddings = []
        all_metadata = []
        
        # Process in batches
        num_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        
        if show_progress:
            progress = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=console
            )
            
            with progress:
                task = progress.add_task("Generating embeddings...", total=num_batches)
                
                for i in range(0, len(texts), self.batch_size):
                    batch_texts = texts[i:i + self.batch_size]
                    batch_metadata = metadata[i:i + self.batch_size]
                    
                    # Tokenize batch
                    inputs = self._tokenize_batch(batch_texts)
                    
                    # Generate embeddings
                    batch_embeddings = self._generate_embeddings_batch(inputs)
                    
                    # Store results
                    all_embeddings.extend(batch_embeddings)
                    all_metadata.extend(batch_metadata)
                    
                    # Memory management
                    self._manage_memory(i // self.batch_size)
                    
                    progress.update(task, advance=1)
        else:
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                batch_metadata = metadata[i:i + self.batch_size]
                
                # Tokenize batch
                inputs = self._tokenize_batch(batch_texts)
                
                # Generate embeddings
                batch_embeddings = self._generate_embeddings_batch(inputs)
                
                # Store results
                all_embeddings.extend(batch_embeddings)
                all_metadata.extend(batch_metadata)
                
                # Memory management
                self._manage_memory(i // self.batch_size)
        
        processing_time = time.time() - start_time
        
        # Get memory usage statistics
        memory_usage = self._get_memory_usage()
        
        # Update statistics
        self.total_processed += len(texts)
        self.total_time += processing_time
        
        logger.info(f"Generated {len(all_embeddings)} embeddings in {processing_time:.2f}s")
        
        return EmbeddingResult(
            embeddings=all_embeddings,
            metadata=all_metadata,
            model_name=self.model_name,
            embedding_dimension=self.embedding_dimension,
            total_embeddings=len(all_embeddings),
            processing_time=processing_time,
            memory_usage=memory_usage
        )
    
    def _get_memory_usage(self) -> Dict[str, float]:
        """
        Get current memory usage statistics.
        
        Returns:
            Dict[str, float]: Memory usage statistics
        """
        memory_stats = {
            "cpu_memory_mb": 0.0,
            "gpu_memory_allocated_gb": 0.0,
            "gpu_memory_reserved_gb": 0.0,
            "gpu_memory_cached_gb": 0.0
        }
        
        # CPU memory (approximate)
        import psutil
        process = psutil.Process()
        memory_stats["cpu_memory_mb"] = process.memory_info().rss / 1024 / 1024
        
        # GPU memory
        if torch.cuda.is_available():
            memory_stats["gpu_memory_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
            memory_stats["gpu_memory_reserved_gb"] = torch.cuda.memory_reserved() / 1e9
            memory_stats["gpu_memory_cached_gb"] = torch.cuda.memory_cached() / 1e9
        
        return memory_stats
    
    def save_embeddings(
        self,
        result: EmbeddingResult,
        output_path: Union[str, Path],
        format: str = "hdf5"
    ) -> None:
        """
        Save embeddings to file.
        
        Args:
            result (EmbeddingResult): Embedding result to save
            output_path (Union[str, Path]): Output file path
            format (str): Output format ("hdf5", "numpy", "json")
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "hdf5":
            self._save_hdf5(result, output_path)
        elif format == "numpy":
            self._save_numpy(result, output_path)
        elif format == "json":
            self._save_json(result, output_path)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Saved embeddings to: {output_path}")
    
    def _save_hdf5(self, result: EmbeddingResult, output_path: Path) -> None:
        """Save embeddings in HDF5 format."""
        with h5py.File(output_path, 'w') as f:
            # Save embeddings
            embeddings_array = np.array(result.embeddings)
            f.create_dataset('embeddings', data=embeddings_array)
            
            # Save metadata
            metadata_group = f.create_group('metadata')
            for i, meta in enumerate(result.metadata):
                meta_group = metadata_group.create_group(f'item_{i}')
                for key, value in meta.items():
                    if isinstance(value, (str, int, float, bool)):
                        meta_group.attrs[key] = value
                    else:
                        meta_group.attrs[key] = str(value)
            
            # Save result metadata
            f.attrs['model_name'] = result.model_name
            f.attrs['embedding_dimension'] = result.embedding_dimension
            f.attrs['total_embeddings'] = result.total_embeddings
            f.attrs['processing_time'] = result.processing_time
    
    def _save_numpy(self, result: EmbeddingResult, output_path: Path) -> None:
        """Save embeddings in NumPy format."""
        embeddings_array = np.array(result.embeddings)
        np.save(output_path, embeddings_array)
        
        # Save metadata separately
        metadata_path = output_path.with_suffix('.metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump({
                'metadata': result.metadata,
                'model_name': result.model_name,
                'embedding_dimension': result.embedding_dimension,
                'total_embeddings': result.total_embeddings,
                'processing_time': result.processing_time
            }, f, indent=2, ensure_ascii=False)
    
    def _save_json(self, result: EmbeddingResult, output_path: Path) -> None:
        """Save embeddings in JSON format."""
        data = {
            'embeddings': [emb.tolist() for emb in result.embeddings],
            'metadata': result.metadata,
            'model_name': result.model_name,
            'embedding_dimension': result.embedding_dimension,
            'total_embeddings': result.total_embeddings,
            'processing_time': result.processing_time,
            'memory_usage': result.memory_usage
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load_embeddings(self, input_path: Union[str, Path]) -> EmbeddingResult:
        """
        Load embeddings from file.
        
        Args:
            input_path (Union[str, Path]): Input file path
            
        Returns:
            EmbeddingResult: Loaded embedding result
        """
        input_path = Path(input_path)
        
        if input_path.suffix == '.h5' or input_path.suffix == '.hdf5':
            return self._load_hdf5(input_path)
        elif input_path.suffix == '.npy':
            return self._load_numpy(input_path)
        elif input_path.suffix == '.json':
            return self._load_json(input_path)
        else:
            raise ValueError(f"Unsupported file format: {input_path.suffix}")
    
    def _load_hdf5(self, input_path: Path) -> EmbeddingResult:
        """Load embeddings from HDF5 format."""
        with h5py.File(input_path, 'r') as f:
            embeddings = [np.array(f['embeddings'][i]) for i in range(len(f['embeddings']))]
            
            # Load metadata
            metadata = []
            metadata_group = f['metadata']
            for key in metadata_group.keys():
                meta = {}
                for attr_name, attr_value in metadata_group[key].attrs.items():
                    meta[attr_name] = attr_value
                metadata.append(meta)
            
            return EmbeddingResult(
                embeddings=embeddings,
                metadata=metadata,
                model_name=f.attrs['model_name'],
                embedding_dimension=f.attrs['embedding_dimension'],
                total_embeddings=f.attrs['total_embeddings'],
                processing_time=f.attrs['processing_time'],
                memory_usage={}
            )
    
    def _load_numpy(self, input_path: Path) -> EmbeddingResult:
        """Load embeddings from NumPy format."""
        embeddings_array = np.load(input_path)
        embeddings = [embeddings_array[i] for i in range(len(embeddings_array))]
        
        # Load metadata
        metadata_path = input_path.with_suffix('.metadata.json')
        with open(metadata_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return EmbeddingResult(
            embeddings=embeddings,
            metadata=data['metadata'],
            model_name=data['model_name'],
            embedding_dimension=data['embedding_dimension'],
            total_embeddings=data['total_embeddings'],
            processing_time=data['processing_time'],
            memory_usage={}
        )
    
    def _load_json(self, input_path: Path) -> EmbeddingResult:
        """Load embeddings from JSON format."""
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        embeddings = [np.array(emb) for emb in data['embeddings']]
        
        return EmbeddingResult(
            embeddings=embeddings,
            metadata=data['metadata'],
            model_name=data['model_name'],
            embedding_dimension=data['embedding_dimension'],
            total_embeddings=data['total_embeddings'],
            processing_time=data['processing_time'],
            memory_usage=data.get('memory_usage', {})
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get processing statistics.
        
        Returns:
            Dict[str, Any]: Processing statistics
        """
        return {
            "total_processed": self.total_processed,
            "total_time": self.total_time,
            "average_time_per_text": self.total_time / max(self.total_processed, 1),
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "device": self.device,
            "batch_size": self.batch_size
        }


def main():
    """
    Main function to demonstrate embedding generation capabilities.
    This function can be used for testing and as an example of how to use the EmbeddingGenerator class.
    """
    console.print("🧠 Embedding Generator Module - Demonstration", style="bold blue")
    
    # Initialize embedding generator
    generator = EmbeddingGenerator()
    
    try:
        # Load model
        generator.load_model()
        
        # Sample texts for demonstration
        sample_texts = [
            "Machine learning is a subset of artificial intelligence.",
            "Deep learning uses neural networks with multiple layers.",
            "Natural language processing helps computers understand human language.",
            "Computer vision enables machines to interpret visual information.",
            "Embedding models convert text into numerical representations."
        ]
        
        # Generate embeddings
        console.print(f"\n📝 Generating embeddings for {len(sample_texts)} sample texts...")
        result = generator.generate_embeddings(sample_texts)
        
        # Display results
        console.print(f"\n✅ Embedding generation completed!")
        console.print(f"📊 Results:")
        console.print(f"  - Total embeddings: {result.total_embeddings}")
        console.print(f"  - Embedding dimension: {result.embedding_dimension}")
        console.print(f"  - Processing time: {result.processing_time:.2f}s")
        console.print(f"  - Average time per text: {result.processing_time/len(sample_texts):.3f}s")
        
        # Show memory usage
        if result.memory_usage:
            console.print(f"\n💾 Memory Usage:")
            for key, value in result.memory_usage.items():
                console.print(f"  - {key}: {value:.2f}")
        
        # Save embeddings
        output_dir = PROCESSED_DATA_DIR / "embeddings_demo"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save in different formats
        generator.save_embeddings(result, output_dir / "embeddings.h5", "hdf5")
        generator.save_embeddings(result, output_dir / "embeddings.npy", "numpy")
        generator.save_embeddings(result, output_dir / "embeddings.json", "json")
        
        console.print(f"\n💾 Embeddings saved to: {output_dir}")
        
        # Show statistics
        stats = generator.get_statistics()
        console.print(f"\n📈 Processing Statistics:")
        for key, value in stats.items():
            console.print(f"  - {key}: {value}")
        
    except Exception as e:
        console.print(f"❌ Error: {str(e)}", style="red")
        logger.error(f"Error in main function: {str(e)}")


if __name__ == "__main__":
    main()
