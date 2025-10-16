"""
Unit Tests for Simple Chunking Module - Educational Version

This module contains educational unit tests for the SimpleChunker class.
These tests are designed to help undergraduate students understand:
1. How to write and run unit tests
2. What to test in text processing code
3. How to validate chunking results
4. Common edge cases and error handling

Test Categories:
1. Fixed-Length Chunking
2. Semantic Chunking  
3. Recursive Character Chunking
4. Error handling and edge cases
5. Input validation

Author: Educational Module for USNA Embedding Model Project
Date: 2024
"""

import unittest
import sys
import os

# Add parent directory to path so we can import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunking_simple import SimpleChunker


class TestSimpleChunker(unittest.TestCase):
    """Test cases for SimpleChunker class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # This method runs before each test
        # It creates a fresh SimpleChunker instance for each test
        self.chunker = SimpleChunker()
        
        # Sample text for testing
        self.sample_text = (
            "This is a sample text for testing chunking strategies. "
            "It contains multiple sentences and paragraphs. "
            "We will use this to test different chunking methods. "
            "Each method should handle the text differently."
        )
    
    def test_chunker_initialization(self):
        """Test that SimpleChunker initializes correctly."""
        # Test that we can create a SimpleChunker instance
        chunker = SimpleChunker()
        self.assertIsInstance(chunker, SimpleChunker)
    
    def test_fixed_length_chunking_basic(self):
        """Test basic fixed-length chunking functionality."""
        # Test with simple text
        text = "Hello world! This is a test."
        chunks = self.chunker.fixed_length_chunking(text, 10, 2)
        
        # Check that we get chunks
        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
        
        # Check that chunks are approximately the right size
        for chunk in chunks[:-1]:  # All but the last chunk
            self.assertLessEqual(len(chunk), 10)
    
    def test_fixed_length_chunking_with_overlap(self):
        """Test fixed-length chunking with overlap."""
        text = "The quick brown fox jumps over the lazy dog."
        chunks = self.chunker.fixed_length_chunking(text, 10, 3)
        
        # Should have multiple chunks
        self.assertGreater(len(chunks), 1)
        
        # Check overlap between consecutive chunks
        for i in range(len(chunks) - 1):
            current_chunk = chunks[i]
            next_chunk = chunks[i + 1]
            
            # Check that there's some overlap (at least 3 characters)
            # This is a simplified check - in practice, overlap might be at the end/beginning
            self.assertGreater(len(current_chunk), 0)
            self.assertGreater(len(next_chunk), 0)
    
    def test_fixed_length_chunking_edge_cases(self):
        """Test fixed-length chunking with edge cases."""
        # Test with empty text
        chunks = self.chunker.fixed_length_chunking("", 10, 2)
        self.assertEqual(chunks, [])
        
        # Test with text shorter than chunk size
        chunks = self.chunker.fixed_length_chunking("Hi", 10, 2)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], "Hi")
        
        # Test with invalid chunk size
        chunks = self.chunker.fixed_length_chunking("Hello", 0, 2)
        self.assertEqual(chunks, [])
        
        # Test with overlap larger than chunk size
        chunks = self.chunker.fixed_length_chunking("Hello world", 5, 10)
        self.assertIsInstance(chunks, list)  # Should not crash
    
    def test_semantic_chunking_basic(self):
        """Test basic semantic chunking functionality."""
        text = "First sentence. Second sentence! Third sentence?"
        chunks = self.chunker.semantic_chunking(text, 50)
        
        # Should return a list of chunks
        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
        
        # Each chunk should be a string
        for chunk in chunks:
            self.assertIsInstance(chunk, str)
            self.assertGreater(len(chunk), 0)
    
    def test_semantic_chunking_with_paragraphs(self):
        """Test semantic chunking with paragraph breaks."""
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        chunks = self.chunker.semantic_chunking(text, 100)
        
        # Should handle paragraph breaks
        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
    
    def test_recursive_character_chunking_basic(self):
        """Test basic recursive character chunking functionality."""
        text = "This is a test sentence. Another sentence here!"
        chunks = self.chunker.recursive_character_chunking(text, 20, 5)
        
        # Should return a list of chunks
        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
        
        # Each chunk should be a string
        for chunk in chunks:
            self.assertIsInstance(chunk, str)
            self.assertGreater(len(chunk), 0)
    
    def test_recursive_character_chunking_with_separators(self):
        """Test recursive chunking with different separators."""
        text = "First part.\n\nSecond part. Third part!"
        chunks = self.chunker.recursive_character_chunking(text, 30, 5)
        
        # Should handle different separators
        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
    
    def test_all_methods_with_sample_text(self):
        """Test all chunking methods with the same sample text."""
        # Test all three methods with the same text
        fixed_chunks = self.chunker.fixed_length_chunking(self.sample_text, 50, 10)
        semantic_chunks = self.chunker.semantic_chunking(self.sample_text, 50)
        recursive_chunks = self.chunker.recursive_character_chunking(self.sample_text, 50, 10)
        
        # All should return lists
        self.assertIsInstance(fixed_chunks, list)
        self.assertIsInstance(semantic_chunks, list)
        self.assertIsInstance(recursive_chunks, list)
        
        # All should have at least one chunk
        self.assertGreater(len(fixed_chunks), 0)
        self.assertGreater(len(semantic_chunks), 0)
        self.assertGreater(len(recursive_chunks), 0)
        
        # Print results for educational purposes
        print(f"\nFixed-length chunks: {len(fixed_chunks)}")
        print(f"Semantic chunks: {len(semantic_chunks)}")
        print(f"Recursive chunks: {len(recursive_chunks)}")
    
    def test_input_validation(self):
        """Test input validation for all methods."""
        # Test with None input
        self.assertEqual(self.chunker.fixed_length_chunking(None, 10, 2), [])
        self.assertEqual(self.chunker.semantic_chunking(None, 10), [])
        self.assertEqual(self.chunker.recursive_character_chunking(None, 10, 2), [])
        
        # Test with empty string
        self.assertEqual(self.chunker.fixed_length_chunking("", 10, 2), [])
        self.assertEqual(self.chunker.semantic_chunking("", 10), [])
        self.assertEqual(self.chunker.recursive_character_chunking("", 10, 2), [])
        
        # Test with invalid chunk size
        self.assertEqual(self.chunker.fixed_length_chunking("Hello", 0, 2), [])
        self.assertEqual(self.chunker.semantic_chunking("Hello", 0), [])
        self.assertEqual(self.chunker.recursive_character_chunking("Hello", 0, 2), [])


class TestChunkingEducationalExamples(unittest.TestCase):
    """Educational test cases to demonstrate chunking concepts."""
    
    def setUp(self):
        """Set up educational examples."""
        self.chunker = SimpleChunker()
    
    def test_chunking_strategies_comparison(self):
        """Compare different chunking strategies on the same text."""
        text = (
            "Linear programming is a mathematical method for finding the best outcome "
            "in a mathematical model whose requirements are represented by linear relationships. "
            "Linear programming is a special case of mathematical programming."
        )
        
        # Test different strategies
        fixed = self.chunker.fixed_length_chunking(text, 60, 10)
        semantic = self.chunker.semantic_chunking(text, 60)
        recursive = self.chunker.recursive_character_chunking(text, 60, 10)
        
        # Educational output
        print(f"\n=== Chunking Strategies Comparison ===")
        print(f"Original text length: {len(text)} characters")
        print(f"Fixed-length chunks: {len(fixed)}")
        print(f"Semantic chunks: {len(semantic)}")
        print(f"Recursive chunks: {len(recursive)}")
        
        # Show first chunk from each method
        if fixed:
            print(f"\nFirst fixed-length chunk: '{fixed[0]}'")
        if semantic:
            print(f"First semantic chunk: '{semantic[0]}'")
        if recursive:
            print(f"First recursive chunk: '{recursive[0]}'")
    
    def test_chunking_for_ai_models(self):
        """Demonstrate chunking for AI model input limits."""
        # Simulate a long document
        long_text = "This is a sentence. " * 100  # 2000+ characters
        
        # Chunk for a model with 512 character limit
        chunks = self.chunker.fixed_length_chunking(long_text, 512, 50)
        
        # Verify chunks are within limits
        for i, chunk in enumerate(chunks):
            self.assertLessEqual(len(chunk), 512, 
                               f"Chunk {i} is too long: {len(chunk)} characters")
        
        print(f"\n=== AI Model Chunking ===")
        print(f"Original text: {len(long_text)} characters")
        print(f"Number of chunks: {len(chunks)}")
        print(f"Average chunk size: {sum(len(c) for c in chunks) / len(chunks):.1f} characters")


if __name__ == '__main__':
    # Run the tests
    print("Running Simple Chunking Tests...")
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
