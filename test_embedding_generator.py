"""
Unit Tests for Embedding Generator Module

This module contains comprehensive unit tests for the EmbeddingGenerator class
and related functionality including model loading, embedding generation,
memory management, and file I/O operations.

Test Categories:
1. EmbeddingGenerator initialization and configuration
2. Model loading and initialization
3. Input validation and preprocessing
4. Embedding generation functionality
5. Memory management and optimization
6. File I/O operations (save/load)
7. Error handling and edge cases
8. Integration tests

Author: AI Assistant
Date: 2024
"""

import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from typing import List, Dict, Any

import torch
import numpy as np
import pytest

# Import the modules under test
from embedding_generator import EmbeddingGenerator, EmbeddingResult


class TestEmbeddingResult(unittest.TestCase):
    """Test cases for EmbeddingResult data structure."""
    
    def test_embedding_result_creation(self):
        """Test creating EmbeddingResult with all fields."""
        embeddings = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        metadata = [{"text": "test1"}, {"text": "test2"}]
        memory_usage = {"gpu_memory_allocated_gb": 1.5}
        
        result = EmbeddingResult(
            embeddings=embeddings,
            metadata=metadata,
            model_name="test_model",
            embedding_dimension=3,
            total_embeddings=2,
            processing_time=1.5,
            memory_usage=memory_usage
        )
        
        self.assertEqual(len(result.embeddings), 2)
        self.assertEqual(len(result.metadata), 2)
        self.assertEqual(result.model_name, "test_model")
        self.assertEqual(result.embedding_dimension, 3)
        self.assertEqual(result.total_embeddings, 2)
        self.assertEqual(result.processing_time, 1.5)
        self.assertEqual(result.memory_usage, memory_usage)
    
    def test_embedding_result_empty(self):
        """Test creating EmbeddingResult with empty data."""
        result = EmbeddingResult(
            embeddings=[],
            metadata=[],
            model_name="test_model",
            embedding_dimension=0,
            total_embeddings=0,
            processing_time=0.0,
            memory_usage={}
        )
        
        self.assertEqual(len(result.embeddings), 0)
        self.assertEqual(len(result.metadata), 0)
        self.assertEqual(result.total_embeddings, 0)


class TestEmbeddingGeneratorInitialization(unittest.TestCase):
    """Test cases for EmbeddingGenerator initialization."""
    
    def test_init_with_defaults(self):
        """Test initialization with default parameters."""
        generator = EmbeddingGenerator()
        
        self.assertIsNotNone(generator.model_name)
        self.assertIsNotNone(generator.device)
        self.assertIsNotNone(generator.torch_dtype)
        self.assertIsNotNone(generator.batch_size)
        self.assertIsNotNone(generator.cache_dir)
        self.assertIsNone(generator.tokenizer)
        self.assertIsNone(generator.model)
        self.assertIsNone(generator.embedding_dimension)
        self.assertEqual(generator.total_processed, 0)
        self.assertEqual(generator.total_time, 0.0)
    
    def test_init_with_custom_params(self):
        """Test initialization with custom parameters."""
        custom_cache_dir = Path("/tmp/custom_cache")
        
        generator = EmbeddingGenerator(
            model_name="custom_model",
            device="cpu",
            torch_dtype="float32",
            batch_size=8,
            cache_dir=custom_cache_dir
        )
        
        self.assertEqual(generator.model_name, "custom_model")
        self.assertEqual(generator.device, "cpu")
        self.assertEqual(generator.torch_dtype, torch.float32)
        self.assertEqual(generator.batch_size, 8)
        self.assertEqual(generator.cache_dir, custom_cache_dir)
    
    def test_init_memory_config(self):
        """Test initialization with memory configuration."""
        generator = EmbeddingGenerator()
        
        self.assertIsNotNone(generator.max_memory_usage)
        self.assertIsNotNone(generator.empty_cache_frequency)
        self.assertGreater(generator.max_memory_usage, 0)
        self.assertGreater(generator.empty_cache_frequency, 0)


class TestModelLoading(unittest.TestCase):
    """Test cases for model loading functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = EmbeddingGenerator()
    
    @patch('embedding_generator.AutoTokenizer.from_pretrained')
    @patch('embedding_generator.AutoConfig.from_pretrained')
    @patch('embedding_generator.AutoModel.from_pretrained')
    def test_load_model_success(self, mock_model, mock_config, mock_tokenizer):
        """Test successful model loading."""
        # Mock tokenizer
        mock_tokenizer.return_value = Mock()
        
        # Mock config
        mock_config_obj = Mock()
        mock_config_obj.hidden_size = 768
        mock_config.return_value = mock_config_obj
        
        # Mock model
        mock_model_obj = Mock()
        mock_model_obj.config.hidden_size = 768
        mock_model_obj.eval.return_value = None
        mock_model_obj.to.return_value = mock_model_obj
        mock_model_obj.half.return_value = mock_model_obj
        mock_model.return_value = mock_model_obj
        
        # Test model loading
        self.generator.load_model()
        
        # Verify calls
        mock_tokenizer.assert_called_once()
        mock_config.assert_called_once()
        mock_model.assert_called_once()
        
        # Verify model properties
        self.assertIsNotNone(self.generator.tokenizer)
        self.assertIsNotNone(self.generator.model)
        self.assertEqual(self.generator.embedding_dimension, 768)
    
    @patch('embedding_generator.AutoTokenizer.from_pretrained')
    def test_load_model_tokenizer_failure(self, mock_tokenizer):
        """Test model loading with tokenizer failure."""
        mock_tokenizer.side_effect = Exception("Tokenizer loading failed")
        
        with self.assertRaises(Exception) as context:
            self.generator.load_model()
        
        self.assertIn("Failed to load model", str(context.exception))
    
    @patch('embedding_generator.AutoTokenizer.from_pretrained')
    @patch('embedding_generator.AutoConfig.from_pretrained')
    @patch('embedding_generator.AutoModel.from_pretrained')
    def test_load_model_cuda_optimization(self, mock_model, mock_config, mock_tokenizer):
        """Test model loading with CUDA optimization."""
        # Set device to CUDA
        self.generator.device = "cuda"
        
        # Mock components
        mock_tokenizer.return_value = Mock()
        mock_config_obj = Mock()
        mock_config_obj.hidden_size = 768
        mock_config.return_value = mock_config_obj
        
        mock_model_obj = Mock()
        mock_model_obj.config.hidden_size = 768
        mock_model_obj.eval.return_value = None
        mock_model_obj.to.return_value = mock_model_obj
        mock_model_obj.half.return_value = mock_model_obj
        mock_model.return_value = mock_model_obj
        
        # Load model
        self.generator.load_model()
        
        # Verify CUDA-specific optimizations
        mock_model_obj.to.assert_called_with("cuda")
        mock_model_obj.half.assert_called_once()  # Half precision for CUDA


class TestInputValidation(unittest.TestCase):
    """Test cases for input validation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = EmbeddingGenerator()
    
    def test_validate_input_valid_texts(self):
        """Test input validation with valid texts."""
        valid_texts = [
            "This is a valid text with sufficient length.",
            "Another valid text for testing purposes.",
            "Yet another valid text to ensure proper validation."
        ]
        
        # Should not raise an exception
        self.generator._validate_input(valid_texts)
    
    def test_validate_input_invalid_types(self):
        """Test input validation with invalid types."""
        # Test with non-list input
        with self.assertRaises(ValueError) as context:
            self.generator._validate_input("not a list")
        self.assertIn("Texts must be a list", str(context.exception))
        
        # Test with empty list
        with self.assertRaises(ValueError) as context:
            self.generator._validate_input([])
        self.assertIn("Texts list cannot be empty", str(context.exception))
    
    def test_validate_input_invalid_text_types(self):
        """Test input validation with invalid text types."""
        invalid_texts = [123, "valid text", None]
        
        with self.assertRaises(ValueError) as context:
            self.generator._validate_input(invalid_texts)
        self.assertIn("Text at index 0 must be a string", str(context.exception))
    
    def test_validate_input_empty_texts(self):
        """Test input validation with empty texts."""
        empty_texts = ["", "valid text", "   "]
        
        with self.assertRaises(ValueError) as context:
            self.generator._validate_input(empty_texts)
        self.assertIn("Text at index 0 cannot be empty", str(context.exception))
    
    def test_validate_input_too_short_texts(self):
        """Test input validation with texts that are too short."""
        short_texts = ["Hi", "valid text", "another valid text"]
        
        with self.assertRaises(ValueError) as context:
            self.generator._validate_input(short_texts)
        self.assertIn("Text at index 0 too short", str(context.exception))
    
    def test_validate_input_too_long_texts(self):
        """Test input validation with texts that are too long."""
        long_text = "A" * 10001  # Exceeds max_chunk_length
        long_texts = [long_text, "valid text"]
        
        with self.assertRaises(ValueError) as context:
            self.generator._validate_input(long_texts)
        self.assertIn("Text at index 0 too long", str(context.exception))


class TestTokenization(unittest.TestCase):
    """Test cases for tokenization functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = EmbeddingGenerator()
        
        # Mock tokenizer
        self.generator.tokenizer = Mock()
        self.generator.device = "cpu"
    
    def test_tokenize_batch(self):
        """Test batch tokenization."""
        texts = ["First text", "Second text", "Third text"]
        
        # Mock tokenizer output
        mock_inputs = {
            'input_ids': torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
            'attention_mask': torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
        }
        self.generator.tokenizer.return_value = mock_inputs
        
        result = self.generator._tokenize_batch(texts)
        
        # Verify tokenizer was called correctly
        self.generator.tokenizer.assert_called_once_with(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        
        # Verify result structure
        self.assertIn('input_ids', result)
        self.assertIn('attention_mask', result)
        self.assertIsInstance(result['input_ids'], torch.Tensor)
        self.assertIsInstance(result['attention_mask'], torch.Tensor)


class TestEmbeddingGeneration(unittest.TestCase):
    """Test cases for embedding generation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = EmbeddingGenerator()
        
        # Mock model and tokenizer
        self.generator.model = Mock()
        self.generator.tokenizer = Mock()
        self.generator.embedding_dimension = 768
        self.generator.device = "cpu"
    
    def test_generate_embeddings_batch(self):
        """Test embedding generation for a batch."""
        # Mock inputs
        inputs = {
            'input_ids': torch.tensor([[1, 2, 3], [4, 5, 6]]),
            'attention_mask': torch.tensor([[1, 1, 1], [1, 1, 1]])
        }
        
        # Mock model output
        mock_outputs = Mock()
        mock_outputs.last_hidden_state = torch.randn(2, 3, 768)  # batch_size, seq_len, hidden_size
        self.generator.model.return_value = mock_outputs
        
        result = self.generator._generate_embeddings_batch(inputs)
        
        # Verify result
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, (2, 768))  # batch_size, hidden_size
        
        # Verify embeddings are normalized
        norms = np.linalg.norm(result, axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=1e-6)
    
    @patch('embedding_generator.time.time')
    def test_generate_embeddings_full(self, mock_time):
        """Test full embedding generation process."""
        # Mock time
        mock_time.side_effect = [0.0, 1.0]  # start_time, end_time
        
        # Mock tokenizer
        mock_inputs = {
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.tensor([[1, 1, 1]])
        }
        self.generator.tokenizer.return_value = mock_inputs
        
        # Mock model output
        mock_outputs = Mock()
        mock_outputs.last_hidden_state = torch.randn(1, 3, 768)
        self.generator.model.return_value = mock_outputs
        
        # Test data
        texts = ["Test text"]
        metadata = [{"text": "Test text"}]
        
        result = self.generator.generate_embeddings(texts, metadata, show_progress=False)
        
        # Verify result
        self.assertIsInstance(result, EmbeddingResult)
        self.assertEqual(result.total_embeddings, 1)
        self.assertEqual(result.embedding_dimension, 768)
        self.assertEqual(result.processing_time, 1.0)
        self.assertEqual(len(result.embeddings), 1)
        self.assertEqual(len(result.metadata), 1)
    
    def test_generate_embeddings_model_not_loaded(self):
        """Test embedding generation without loaded model."""
        texts = ["Test text"]
        
        with self.assertRaises(RuntimeError) as context:
            self.generator.generate_embeddings(texts)
        
        self.assertIn("Model not loaded", str(context.exception))
    
    def test_generate_embeddings_metadata_mismatch(self):
        """Test embedding generation with metadata length mismatch."""
        texts = ["Text 1", "Text 2"]
        metadata = [{"text": "Text 1"}]  # Only one metadata item
        
        with self.assertRaises(ValueError) as context:
            self.generator.generate_embeddings(texts, metadata)
        
        self.assertIn("Metadata length must match texts length", str(context.exception))


class TestMemoryManagement(unittest.TestCase):
    """Test cases for memory management functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = EmbeddingGenerator()
        self.generator.device = "cuda"
        self.generator.empty_cache_frequency = 2
    
    @patch('embedding_generator.torch.cuda.empty_cache')
    @patch('embedding_generator.torch.cuda.is_available')
    def test_manage_memory_cuda(self, mock_cuda_available, mock_empty_cache):
        """Test memory management with CUDA."""
        mock_cuda_available.return_value = True
        
        # Test with step count that triggers cache clearing
        self.generator._manage_memory(2)
        mock_empty_cache.assert_called_once()
    
    @patch('embedding_generator.torch.cuda.empty_cache')
    @patch('embedding_generator.torch.cuda.is_available')
    def test_manage_memory_no_clear(self, mock_cuda_available, mock_empty_cache):
        """Test memory management without cache clearing."""
        mock_cuda_available.return_value = True
        
        # Test with step count that doesn't trigger cache clearing
        self.generator._manage_memory(1)
        mock_empty_cache.assert_not_called()
    
    def test_manage_memory_cpu(self):
        """Test memory management with CPU device."""
        self.generator.device = "cpu"
        
        # Should not raise an exception
        self.generator._manage_memory(1)
    
    @patch('embedding_generator.psutil.Process')
    @patch('embedding_generator.torch.cuda.is_available')
    def test_get_memory_usage(self, mock_cuda_available, mock_process):
        """Test memory usage statistics."""
        # Mock CPU memory
        mock_process.return_value.memory_info.return_value.rss = 1024 * 1024 * 100  # 100MB
        
        # Mock CUDA availability
        mock_cuda_available.return_value = True
        
        # Mock CUDA memory functions
        with patch('embedding_generator.torch.cuda.memory_allocated') as mock_allocated, \
             patch('embedding_generator.torch.cuda.memory_reserved') as mock_reserved, \
             patch('embedding_generator.torch.cuda.memory_cached') as mock_cached:
            
            mock_allocated.return_value = 1024**3  # 1GB
            mock_reserved.return_value = 2 * 1024**3  # 2GB
            mock_cached.return_value = 512 * 1024**3  # 512MB
            
            memory_usage = self.generator._get_memory_usage()
            
            self.assertIn('cpu_memory_mb', memory_usage)
            self.assertIn('gpu_memory_allocated_gb', memory_usage)
            self.assertIn('gpu_memory_reserved_gb', memory_usage)
            self.assertIn('gpu_memory_cached_gb', memory_usage)
            
            self.assertEqual(memory_usage['cpu_memory_mb'], 100.0)
            self.assertEqual(memory_usage['gpu_memory_allocated_gb'], 1.0)
            self.assertEqual(memory_usage['gpu_memory_reserved_gb'], 2.0)
            self.assertEqual(memory_usage['gpu_memory_cached_gb'], 0.5)


class TestFileIO(unittest.TestCase):
    """Test cases for file I/O operations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = EmbeddingGenerator()
        
        # Create sample embedding result
        self.sample_result = EmbeddingResult(
            embeddings=[np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])],
            metadata=[{"text": "test1"}, {"text": "test2"}],
            model_name="test_model",
            embedding_dimension=3,
            total_embeddings=2,
            processing_time=1.5,
            memory_usage={"gpu_memory_allocated_gb": 1.0}
        )
    
    def test_save_embeddings_hdf5(self):
        """Test saving embeddings in HDF5 format."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test.h5"
            
            self.generator.save_embeddings(self.sample_result, output_path, "hdf5")
            
            # Verify file was created
            self.assertTrue(output_path.exists())
            
            # Verify file can be loaded
            loaded_result = self.generator.load_embeddings(output_path)
            self.assertEqual(loaded_result.total_embeddings, 2)
            self.assertEqual(loaded_result.embedding_dimension, 3)
    
    def test_save_embeddings_numpy(self):
        """Test saving embeddings in NumPy format."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test.npy"
            
            self.generator.save_embeddings(self.sample_result, output_path, "numpy")
            
            # Verify files were created
            self.assertTrue(output_path.exists())
            self.assertTrue(output_path.with_suffix('.metadata.json').exists())
    
    def test_save_embeddings_json(self):
        """Test saving embeddings in JSON format."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test.json"
            
            self.generator.save_embeddings(self.sample_result, output_path, "json")
            
            # Verify file was created
            self.assertTrue(output_path.exists())
            
            # Verify file content
            with open(output_path, 'r') as f:
                data = json.load(f)
            
            self.assertEqual(data['total_embeddings'], 2)
            self.assertEqual(data['embedding_dimension'], 3)
            self.assertEqual(len(data['embeddings']), 2)
    
    def test_save_embeddings_unsupported_format(self):
        """Test saving embeddings with unsupported format."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test.txt"
            
            with self.assertRaises(ValueError) as context:
                self.generator.save_embeddings(self.sample_result, output_path, "txt")
            
            self.assertIn("Unsupported format", str(context.exception))
    
    def test_load_embeddings_unsupported_format(self):
        """Test loading embeddings with unsupported format."""
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "test.txt"
            input_path.write_text("not a valid embedding file")
            
            with self.assertRaises(ValueError) as context:
                self.generator.load_embeddings(input_path)
            
            self.assertIn("Unsupported file format", str(context.exception))


class TestStatistics(unittest.TestCase):
    """Test cases for statistics functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = EmbeddingGenerator()
        self.generator.total_processed = 100
        self.generator.total_time = 50.0
        self.generator.embedding_dimension = 768
    
    def test_get_statistics(self):
        """Test getting processing statistics."""
        stats = self.generator.get_statistics()
        
        self.assertEqual(stats['total_processed'], 100)
        self.assertEqual(stats['total_time'], 50.0)
        self.assertEqual(stats['average_time_per_text'], 0.5)
        self.assertEqual(stats['embedding_dimension'], 768)
        self.assertIn('model_name', stats)
        self.assertIn('device', stats)
        self.assertIn('batch_size', stats)
    
    def test_get_statistics_zero_processed(self):
        """Test statistics with zero processed texts."""
        self.generator.total_processed = 0
        self.generator.total_time = 0.0
        
        stats = self.generator.get_statistics()
        
        self.assertEqual(stats['total_processed'], 0)
        self.assertEqual(stats['total_time'], 0.0)
        self.assertEqual(stats['average_time_per_text'], 0.0)


class TestIntegration(unittest.TestCase):
    """Integration tests for the embedding generator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = EmbeddingGenerator()
    
    @patch('embedding_generator.AutoTokenizer.from_pretrained')
    @patch('embedding_generator.AutoConfig.from_pretrained')
    @patch('embedding_generator.AutoModel.from_pretrained')
    def test_full_workflow(self, mock_model, mock_config, mock_tokenizer):
        """Test the complete embedding generation workflow."""
        # Mock model loading
        mock_tokenizer.return_value = Mock()
        mock_config_obj = Mock()
        mock_config_obj.hidden_size = 768
        mock_config.return_value = mock_config_obj
        
        mock_model_obj = Mock()
        mock_model_obj.config.hidden_size = 768
        mock_model_obj.eval.return_value = None
        mock_model_obj.to.return_value = mock_model_obj
        mock_model_obj.half.return_value = mock_model_obj
        mock_model.return_value = mock_model_obj
        
        # Load model
        self.generator.load_model()
        
        # Mock tokenizer and model for embedding generation
        mock_inputs = {
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.tensor([[1, 1, 1]])
        }
        self.generator.tokenizer.return_value = mock_inputs
        
        mock_outputs = Mock()
        mock_outputs.last_hidden_state = torch.randn(1, 3, 768)
        self.generator.model.return_value = mock_outputs
        
        # Generate embeddings
        texts = ["Test text for integration testing"]
        result = self.generator.generate_embeddings(texts, show_progress=False)
        
        # Verify result
        self.assertIsInstance(result, EmbeddingResult)
        self.assertEqual(result.total_embeddings, 1)
        self.assertEqual(result.embedding_dimension, 768)
        self.assertGreater(result.processing_time, 0)
        
        # Verify statistics were updated
        stats = self.generator.get_statistics()
        self.assertEqual(stats['total_processed'], 1)
        self.assertGreater(stats['total_time'], 0)
    
    def test_error_handling_robustness(self):
        """Test error handling with various edge cases."""
        # Test with model not loaded
        with self.assertRaises(RuntimeError):
            self.generator.generate_embeddings(["test"])
        
        # Test with invalid inputs
        with self.assertRaises(ValueError):
            self.generator.generate_embeddings([])
        
        with self.assertRaises(ValueError):
            self.generator.generate_embeddings(["test"], [{"text": "test"}, {"text": "extra"}])  # Mismatch


# Pytest fixtures for more advanced testing
@pytest.fixture
def sample_embedding_generator():
    """Fixture providing a sample EmbeddingGenerator instance."""
    return EmbeddingGenerator()


@pytest.fixture
def sample_embedding_result():
    """Fixture providing a sample EmbeddingResult instance."""
    return EmbeddingResult(
        embeddings=[np.array([1.0, 2.0, 3.0])],
        metadata=[{"text": "test"}],
        model_name="test_model",
        embedding_dimension=3,
        total_embeddings=1,
        processing_time=1.0,
        memory_usage={}
    )


def test_generator_with_pytest(sample_embedding_generator):
    """Test EmbeddingGenerator using pytest."""
    assert sample_embedding_generator is not None
    assert sample_embedding_generator.model is None
    assert sample_embedding_generator.tokenizer is None


def test_embedding_result_with_pytest(sample_embedding_result):
    """Test EmbeddingResult using pytest."""
    assert sample_embedding_result.total_embeddings == 1
    assert sample_embedding_result.embedding_dimension == 3
    assert len(sample_embedding_result.embeddings) == 1


if __name__ == "__main__":
    # Run the unit tests
    unittest.main(verbosity=2)
