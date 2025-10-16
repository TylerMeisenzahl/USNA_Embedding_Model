"""
Unit Tests for Simple Embedding Generator Module - Educational Version

This module contains educational unit tests for the SimpleOllamaEmbeddingGenerator class.
These tests are designed to help undergraduate students understand:
1. How to test API-based functionality
2. How to mock external services for testing
3. How to validate embedding generation results
4. How to handle network errors and timeouts

Test Categories:
1. EmbeddingGenerator initialization
2. Ollama API connection testing
3. Embedding generation functionality
4. Batch processing
5. Error handling and edge cases

Author: Educational Module for USNA Embedding Model Project
Date: 2024
"""

import unittest
import sys
import os
from unittest.mock import Mock, patch, MagicMock
import numpy as np

# Add parent directory to path so we can import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embedding_ollama_simple import SimpleOllamaEmbeddingGenerator


class TestSimpleOllamaEmbeddingGenerator(unittest.TestCase):
    """Test cases for SimpleOllamaEmbeddingGenerator class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # This method runs before each test
        # It creates a fresh SimpleOllamaEmbeddingGenerator instance for each test
        self.generator = SimpleOllamaEmbeddingGenerator()
    
    def test_generator_initialization(self):
        """Test that SimpleOllamaEmbeddingGenerator initializes correctly."""
        # Test that we can create a SimpleOllamaEmbeddingGenerator instance
        generator = SimpleOllamaEmbeddingGenerator()
        self.assertIsInstance(generator, SimpleOllamaEmbeddingGenerator)
    
    def test_check_ollama_connection_with_mock(self):
        """Test Ollama connection check with mocked requests."""
        with patch('requests.get') as mock_get:
            # Mock successful connection
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"status": "ok"}
            mock_get.return_value = mock_response
            
            # Test connection check
            result = self.generator.check_ollama_connection()
            self.assertTrue(result)
    
    def test_check_ollama_connection_failure(self):
        """Test Ollama connection check when connection fails."""
        with patch('requests.get') as mock_get:
            # Mock connection failure
            mock_get.side_effect = Exception("Connection failed")
            
            # Test connection check - this will raise an exception, which is expected
            with self.assertRaises(Exception):
                self.generator.check_ollama_connection()
    
    def test_check_model_availability_with_mock(self):
        """Test model availability check with mocked requests."""
        with patch('requests.get') as mock_get:
            # Mock successful model check
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "models": [
                    {"name": "snowflake-arctic-embed2:latest", "size": 1000000000},
                    {"name": "other-model", "size": 2000000000}
                ]
            }
            mock_get.return_value = mock_response
            
            # Test model availability check
            result = self.generator.check_model_availability()
            self.assertTrue(result)
    
    def test_check_model_availability_model_not_found(self):
        """Test model availability check when model is not found."""
        with patch('requests.get') as mock_get:
            # Mock model not found
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "models": [
                    {"name": "other-model", "size": 2000000000}
                ]
            }
            mock_get.return_value = mock_response
            
            # Test model availability check
            result = self.generator.check_model_availability()
            self.assertFalse(result)
    
    def test_generate_embedding_with_mock(self):
        """Test single embedding generation with mocked API."""
        with patch('requests.post') as mock_post:
            # Mock successful API response
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "embedding": [0.1, 0.2, 0.3, 0.4, 0.5]  # Sample embedding vector
            }
            mock_post.return_value = mock_response
            
            # Test embedding generation
            text = "This is a sample text for embedding."
            result = self.generator.generate_embedding(text)
            
            # Should return a list of floats
            self.assertIsInstance(result, list)
            self.assertEqual(len(result), 5)
            self.assertTrue(all(isinstance(x, (int, float)) for x in result))
    
    def test_generate_embedding_api_failure(self):
        """Test embedding generation when API fails."""
        with patch('requests.post') as mock_post:
            # Mock API failure
            mock_post.side_effect = Exception("API request failed")
            
            # Test embedding generation - this will raise an exception, which is expected
            text = "This is a sample text for embedding."
            with self.assertRaises(Exception):
                self.generator.generate_embedding(text)
    
    def test_generate_embeddings_with_mock(self):
        """Test batch embedding generation with mocked API."""
        with patch('requests.post') as mock_post:
            # Mock successful API responses
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "embedding": [0.1, 0.2, 0.3, 0.4, 0.5]  # Sample embedding vector
            }
            mock_post.return_value = mock_response
            
            # Test batch embedding generation
            texts = [
                "This is the first text.",
                "This is the second text.",
                "This is the third text."
            ]
            results = self.generator.generate_embeddings(texts)
            
            # Should return a list of embeddings
            self.assertIsInstance(results, list)
            self.assertEqual(len(results), len(texts))
            
            # Each result should be a list of floats
            for result in results:
                self.assertIsInstance(result, list)
                self.assertTrue(all(isinstance(x, (int, float)) for x in result))
    
    def test_generate_embedding_with_empty_text(self):
        """Test embedding generation with empty text."""
        result = self.generator.generate_embedding("")
        self.assertIsNone(result)
        
        result = self.generator.generate_embedding(None)
        self.assertIsNone(result)
    
    def test_generate_embeddings_with_empty_list(self):
        """Test batch embedding generation with empty list."""
        result = self.generator.generate_embeddings([])
        self.assertIsNone(result)
        
        result = self.generator.generate_embeddings(None)
        self.assertIsNone(result)
    
    def test_generate_embeddings_with_mixed_input(self):
        """Test batch embedding generation with mixed valid/invalid inputs."""
        with patch('requests.post') as mock_post:
            # Mock successful API response
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "embedding": [0.1, 0.2, 0.3, 0.4, 0.5]
            }
            mock_post.return_value = mock_response
            
            # Test with mixed inputs
            texts = [
                "Valid text 1",
                "",  # Empty text
                "Valid text 2",
                None,  # None text
                "Valid text 3"
            ]
            
            results = self.generator.generate_embeddings(texts)
            
            # Should handle mixed inputs gracefully
            self.assertIsInstance(results, list)
            # Should have results for valid texts only
            self.assertGreater(len(results), 0)
    
    def test_setup_model_success(self):
        """Test successful model setup."""
        with patch.object(self.generator, 'check_ollama_connection', return_value=True), \
             patch.object(self.generator, 'check_model_availability', return_value=True):
            
            result = self.generator.setup_model()
            self.assertTrue(result)
    
    def test_setup_model_connection_failure(self):
        """Test model setup when connection fails."""
        with patch.object(self.generator, 'check_ollama_connection', return_value=False):
            result = self.generator.setup_model()
            self.assertFalse(result)
    
    def test_setup_model_availability_failure(self):
        """Test model setup when model is not available."""
        with patch.object(self.generator, 'check_ollama_connection', return_value=True), \
             patch.object(self.generator, 'check_model_availability', return_value=False):
            
            result = self.generator.setup_model()
            self.assertFalse(result)


class TestEmbeddingGenerationEducationalExamples(unittest.TestCase):
    """Educational test cases to demonstrate embedding generation concepts."""
    
    def setUp(self):
        """Set up educational examples."""
        self.generator = SimpleOllamaEmbeddingGenerator()
    
    def test_embedding_generation_workflow(self):
        """Demonstrate the complete embedding generation workflow."""
        print(f"\n=== Embedding Generation Workflow Demo ===")
        
        # Sample texts for testing
        sample_texts = [
            "Linear programming is a mathematical optimization method.",
            "The simplex algorithm solves linear programming problems efficiently.",
            "Integer programming extends linear programming with integer constraints."
        ]
        
        print(f"Testing with {len(sample_texts)} sample texts")
        
        # Test each text individually
        for i, text in enumerate(sample_texts):
            print(f"\nText {i+1}: {text[:50]}...")
            
            # This would normally make an API call, but we'll just test the structure
            # In a real test, you might mock the API call
            print(f"   - Would generate embedding vector for this text")
            print(f"   - Expected: 1024-dimensional vector (for snowflake-arctic-embed2)")
    
    def test_embedding_vector_properties(self):
        """Demonstrate properties of embedding vectors."""
        print(f"\n=== Embedding Vector Properties ===")
        
        # Simulate embedding vectors (normally from API)
        sample_embeddings = [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5, 0.6],
            [0.3, 0.4, 0.5, 0.6, 0.7]
        ]
        
        for i, embedding in enumerate(sample_embeddings):
            print(f"\nEmbedding {i+1}:")
            print(f"   - Dimension: {len(embedding)}")
            print(f"   - Values: {embedding}")
            print(f"   - Magnitude: {np.linalg.norm(embedding):.3f}")
        
        # Calculate similarity between embeddings
        if len(sample_embeddings) >= 2:
            embedding1 = np.array(sample_embeddings[0])
            embedding2 = np.array(sample_embeddings[1])
            
            # Cosine similarity
            similarity = np.dot(embedding1, embedding2) / (
                np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
            )
            print(f"\nCosine similarity between embeddings 1 and 2: {similarity:.3f}")
    
    def test_error_handling_examples(self):
        """Demonstrate error handling in embedding generation."""
        print(f"\n=== Error Handling Examples ===")
        
        # Test various error scenarios
        error_scenarios = [
            ("Empty text", ""),
            ("None text", None),
            ("Very short text", "Hi"),
            ("Very long text", "A" * 10000),
        ]
        
        for scenario_name, text in error_scenarios:
            print(f"\n{scenario_name}:")
            # In a real test, you would test the actual behavior
            print(f"   - Input: {str(text)[:30]}...")
            print(f"   - Expected: Graceful handling without crashing")
    
    def test_batch_processing_concepts(self):
        """Demonstrate batch processing concepts."""
        print(f"\n=== Batch Processing Concepts ===")
        
        # Simulate batch processing
        batch_sizes = [1, 5, 10, 50]
        
        for batch_size in batch_sizes:
            print(f"\nBatch size: {batch_size}")
            print(f"   - Number of API calls: {batch_size}")
            print(f"   - Expected processing time: {batch_size * 2:.1f} seconds")
            print(f"   - Memory usage: {batch_size * 1024 * 4 / 1024:.1f} KB")


if __name__ == '__main__':
    # Run the tests
    print("Running Simple Embedding Generator Tests...")
    print("=" * 50)
    
    # Create a test suite
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    
    # Run the tests with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 50)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback}")
    
    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback}")
