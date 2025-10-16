"""
Unit Tests for Chunking Strategies Module

This module contains comprehensive unit tests for all chunking strategies including
FixedLengthChunker, SemanticChunker, RecursiveChunker, and ChunkingManager.

Test Categories:
1. BaseChunker abstract class functionality
2. FixedLengthChunker implementation
3. SemanticChunker implementation
4. RecursiveChunker implementation
5. ChunkingManager orchestration
6. ChunkMetadata and ChunkingResult data structures
7. Error handling and edge cases
8. Integration tests

Author: AI Assistant
Date: 2024
"""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from typing import List, Dict, Any

import pytest

# Import the modules under test
from chunking_strategies import (
    BaseChunker,
    FixedLengthChunker,
    SemanticChunker,
    RecursiveChunker,
    ChunkingManager,
    ChunkMetadata,
    ChunkingResult
)


class TestChunkMetadata(unittest.TestCase):
    """Test cases for ChunkMetadata data structure."""
    
    def test_chunk_metadata_creation(self):
        """Test creating ChunkMetadata with all fields."""
        metadata = ChunkMetadata(
            chunk_id="test_chunk_001",
            source_document="test_doc.pdf",
            chunk_index=0,
            chunk_method="fixed_length",
            start_position=0,
            end_position=100,
            char_count=100,
            word_count=20,
            token_count=25,
            page_number=1,
            section_title="Introduction"
        )
        
        self.assertEqual(metadata.chunk_id, "test_chunk_001")
        self.assertEqual(metadata.source_document, "test_doc.pdf")
        self.assertEqual(metadata.chunk_index, 0)
        self.assertEqual(metadata.chunk_method, "fixed_length")
        self.assertEqual(metadata.start_position, 0)
        self.assertEqual(metadata.end_position, 100)
        self.assertEqual(metadata.char_count, 100)
        self.assertEqual(metadata.word_count, 20)
        self.assertEqual(metadata.token_count, 25)
        self.assertEqual(metadata.page_number, 1)
        self.assertEqual(metadata.section_title, "Introduction")
    
    def test_chunk_metadata_optional_fields(self):
        """Test creating ChunkMetadata with optional fields as None."""
        metadata = ChunkMetadata(
            chunk_id="test_chunk_002",
            source_document="test_doc.pdf",
            chunk_index=1,
            chunk_method="semantic",
            start_position=100,
            end_position=200,
            char_count=100,
            word_count=20,
            token_count=25
        )
        
        self.assertIsNone(metadata.page_number)
        self.assertIsNone(metadata.section_title)


class TestChunkingResult(unittest.TestCase):
    """Test cases for ChunkingResult data structure."""
    
    def test_chunking_result_creation(self):
        """Test creating ChunkingResult with all fields."""
        chunks = ["chunk1", "chunk2", "chunk3"]
        metadata = [
            ChunkMetadata("id1", "doc1", 0, "method", 0, 10, 10, 2, 3),
            ChunkMetadata("id2", "doc1", 1, "method", 10, 20, 10, 2, 3),
            ChunkMetadata("id3", "doc1", 2, "method", 20, 30, 10, 2, 3)
        ]
        
        result = ChunkingResult(
            chunks=chunks,
            metadata=metadata,
            chunking_method="test_method",
            total_chunks=3,
            total_characters=30,
            total_words=6,
            processing_time=0.5
        )
        
        self.assertEqual(result.chunks, chunks)
        self.assertEqual(result.metadata, metadata)
        self.assertEqual(result.chunking_method, "test_method")
        self.assertEqual(result.total_chunks, 3)
        self.assertEqual(result.total_characters, 30)
        self.assertEqual(result.total_words, 6)
        self.assertEqual(result.processing_time, 0.5)


class TestBaseChunker(unittest.TestCase):
    """Test cases for BaseChunker abstract class."""
    
    def test_base_chunker_initialization(self):
        """Test BaseChunker initialization."""
        # Create a concrete implementation for testing
        class TestChunker(BaseChunker):
            def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
                return ChunkingResult(
                    chunks=["test"],
                    metadata=[],
                    chunking_method=self.method_name,
                    total_chunks=1,
                    total_characters=len(text),
                    total_words=len(text.split()),
                    processing_time=0.0
                )
        
        chunker = TestChunker("test_method")
        self.assertEqual(chunker.method_name, "test_method")
    
    def test_validate_input_valid_text(self):
        """Test input validation with valid text."""
        class TestChunker(BaseChunker):
            def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
                return ChunkingResult([], [], "", 0, 0, 0, 0.0)
        
        chunker = TestChunker("test")
        # Should not raise an exception
        chunker._validate_input("This is valid text with sufficient length")
    
    def test_validate_input_invalid_types(self):
        """Test input validation with invalid types."""
        class TestChunker(BaseChunker):
            def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
                return ChunkingResult([], [], "", 0, 0, 0, 0.0)
        
        chunker = TestChunker("test")
        
        # Test with non-string input
        with self.assertRaises(ValueError) as context:
            chunker._validate_input(123)
        self.assertIn("Text must be a string", str(context.exception))
    
    def test_validate_input_empty_text(self):
        """Test input validation with empty text."""
        class TestChunker(BaseChunker):
            def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
                return ChunkingResult([], [], "", 0, 0, 0, 0.0)
        
        chunker = TestChunker("test")
        
        # Test with empty text
        with self.assertRaises(ValueError) as context:
            chunker._validate_input("")
        self.assertIn("Text cannot be empty", str(context.exception))
        
        # Test with whitespace-only text
        with self.assertRaises(ValueError) as context:
            chunker._validate_input("   \n\t   ")
        self.assertIn("Text cannot be empty", str(context.exception))
    
    def test_validate_input_too_short(self):
        """Test input validation with text that's too short."""
        class TestChunker(BaseChunker):
            def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
                return ChunkingResult([], [], "", 0, 0, 0, 0.0)
        
        chunker = TestChunker("test")
        
        # Test with text that's too short (less than 10 characters)
        with self.assertRaises(ValueError) as context:
            chunker._validate_input("short")
        self.assertIn("Text too short", str(context.exception))
    
    def test_create_chunk_metadata(self):
        """Test creating chunk metadata."""
        class TestChunker(BaseChunker):
            def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
                return ChunkingResult([], [], "", 0, 0, 0, 0.0)
        
        chunker = TestChunker("test_method")
        
        metadata = chunker._create_chunk_metadata(
            chunk="This is a test chunk",
            chunk_id="test_001",
            source_document="test_doc.pdf",
            chunk_index=0,
            start_position=0,
            end_position=20,
            page_number=1,
            section_title="Test Section"
        )
        
        self.assertEqual(metadata.chunk_id, "test_001")
        self.assertEqual(metadata.source_document, "test_doc.pdf")
        self.assertEqual(metadata.chunk_index, 0)
        self.assertEqual(metadata.chunk_method, "test_method")
        self.assertEqual(metadata.start_position, 0)
        self.assertEqual(metadata.end_position, 20)
        self.assertEqual(metadata.char_count, 20)
        self.assertEqual(metadata.word_count, 5)
        self.assertEqual(metadata.page_number, 1)
        self.assertEqual(metadata.section_title, "Test Section")
    
    def test_estimate_token_count(self):
        """Test token count estimation."""
        class TestChunker(BaseChunker):
            def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
                return ChunkingResult([], [], "", 0, 0, 0, 0.0)
        
        chunker = TestChunker("test")
        
        # Test with different text lengths
        self.assertEqual(chunker._estimate_token_count(""), 0)
        self.assertEqual(chunker._estimate_token_count("test"), 1)  # 4 chars / 4 = 1
        self.assertEqual(chunker._estimate_token_count("This is a longer text"), 5)  # 20 chars / 4 = 5


class TestFixedLengthChunker(unittest.TestCase):
    """Test cases for FixedLengthChunker."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.chunker = FixedLengthChunker(chunk_size=50, overlap=10)
    
    def test_initialization_default_params(self):
        """Test initialization with default parameters."""
        chunker = FixedLengthChunker()
        self.assertEqual(chunker.chunk_size, 512)  # From config
        self.assertEqual(chunker.overlap, 50)  # From config
    
    def test_initialization_custom_params(self):
        """Test initialization with custom parameters."""
        chunker = FixedLengthChunker(chunk_size=100, overlap=20)
        self.assertEqual(chunker.chunk_size, 100)
        self.assertEqual(chunker.overlap, 20)
    
    def test_initialization_invalid_params(self):
        """Test initialization with invalid parameters."""
        # Test negative chunk size
        with self.assertRaises(ValueError) as context:
            FixedLengthChunker(chunk_size=-1)
        self.assertIn("Chunk size must be positive", str(context.exception))
        
        # Test negative overlap
        with self.assertRaises(ValueError) as context:
            FixedLengthChunker(overlap=-1)
        self.assertIn("Overlap cannot be negative", str(context.exception))
        
        # Test overlap >= chunk size
        with self.assertRaises(ValueError) as context:
            FixedLengthChunker(chunk_size=50, overlap=50)
        self.assertIn("Overlap must be less than chunk size", str(context.exception))
    
    def test_chunk_text_short_text(self):
        """Test chunking with text shorter than chunk size."""
        text = "This is a short text."
        result = self.chunker.chunk_text(text, "test_doc")
        
        self.assertEqual(result.total_chunks, 1)
        self.assertEqual(len(result.chunks), 1)
        self.assertEqual(result.chunks[0], text)
        self.assertEqual(result.chunking_method, "fixed_length")
    
    def test_chunk_text_exact_chunk_size(self):
        """Test chunking with text exactly the chunk size."""
        text = "A" * 50  # Exactly 50 characters
        result = self.chunker.chunk_text(text, "test_doc")
        
        self.assertEqual(result.total_chunks, 1)
        self.assertEqual(len(result.chunks), 1)
        self.assertEqual(result.chunks[0], text)
    
    def test_chunk_text_multiple_chunks(self):
        """Test chunking with text that requires multiple chunks."""
        text = "A" * 100  # 100 characters, should create 3 chunks (50, 50, 50 with overlap)
        result = self.chunker.chunk_text(text, "test_doc")
        
        # With chunk_size=50 and overlap=10:
        # Chunk 1: 0-50
        # Chunk 2: 40-90 (overlap of 10)
        # Chunk 3: 80-100 (overlap of 10)
        self.assertEqual(result.total_chunks, 3)
        self.assertEqual(len(result.chunks), 3)
        
        # Check that chunks have correct sizes
        self.assertEqual(len(result.chunks[0]), 50)
        self.assertEqual(len(result.chunks[1]), 50)
        self.assertEqual(len(result.chunks[2]), 20)  # Remaining characters
    
    def test_chunk_text_overlap_verification(self):
        """Test that chunks have proper overlap."""
        text = "This is a longer text that will be split into multiple chunks with overlap."
        result = self.chunker.chunk_text(text, "test_doc")
        
        if len(result.chunks) > 1:
            # Check that consecutive chunks have overlap
            chunk1_end = result.chunks[0][-10:]  # Last 10 characters of first chunk
            chunk2_start = result.chunks[1][:10]  # First 10 characters of second chunk
            
            # The overlap should be the same
            self.assertEqual(chunk1_end, chunk2_start)
    
    def test_chunk_text_metadata_creation(self):
        """Test that chunk metadata is created correctly."""
        text = "This is a test text for metadata verification."
        result = self.chunker.chunk_text(text, "test_doc")
        
        self.assertEqual(len(result.metadata), len(result.chunks))
        
        for i, metadata in enumerate(result.metadata):
            self.assertEqual(metadata.chunk_index, i)
            self.assertEqual(metadata.source_document, "test_doc")
            self.assertEqual(metadata.chunk_method, "fixed_length")
            self.assertEqual(metadata.char_count, len(result.chunks[i]))
            self.assertEqual(metadata.word_count, len(result.chunks[i].split()))
    
    def test_chunk_text_empty_chunks_filtered(self):
        """Test that empty chunks are filtered out."""
        # Create text that would result in empty chunks
        text = "A" * 10 + " " * 20 + "B" * 10  # Text with large whitespace
        result = self.chunker.chunk_text(text, "test_doc")
        
        # All chunks should have content
        for chunk in result.chunks:
            self.assertTrue(chunk.strip())


class TestSemanticChunker(unittest.TestCase):
    """Test cases for SemanticChunker."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.chunker = SemanticChunker(max_chunk_size=100, chunk_overlap=10)
    
    def test_initialization(self):
        """Test SemanticChunker initialization."""
        self.assertEqual(self.chunker.max_chunk_size, 100)
        self.assertEqual(self.chunker.chunk_overlap, 10)
        self.assertEqual(self.chunker.min_chunk_size, 50)  # From config
    
    @patch('chunking_strategies.spacy.load')
    def test_initialize_nlp_models_spacy_success(self, mock_spacy_load):
        """Test NLP model initialization with spaCy success."""
        mock_nlp = Mock()
        mock_spacy_load.return_value = mock_nlp
        
        chunker = SemanticChunker()
        self.assertTrue(chunker.use_spacy)
        self.assertEqual(chunker.nlp, mock_nlp)
    
    @patch('chunking_strategies.spacy.load')
    @patch('chunking_strategies.nltk.download')
    def test_initialize_nlp_models_spacy_fallback(self, mock_nltk_download, mock_spacy_load):
        """Test NLP model initialization with spaCy fallback to NLTK."""
        mock_spacy_load.side_effect = OSError("Model not found")
        
        chunker = SemanticChunker()
        self.assertFalse(chunker.use_spacy)
        self.assertIsNone(chunker.nlp)
        mock_nltk_download.assert_called_once_with('punkt', quiet=True)
    
    def test_chunk_text_short_paragraphs(self):
        """Test chunking with short paragraphs."""
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        result = self.chunker.chunk_text(text, "test_doc")
        
        # Should create one chunk per paragraph
        self.assertEqual(result.total_chunks, 3)
        self.assertEqual(len(result.chunks), 3)
        self.assertEqual(result.chunking_method, "semantic")
    
    def test_chunk_text_long_paragraph(self):
        """Test chunking with a long paragraph that needs sentence splitting."""
        # Create a long paragraph
        sentences = ["This is sentence one. "] * 10  # 10 sentences
        long_paragraph = "".join(sentences)
        text = f"{long_paragraph}\n\nShort paragraph."
        
        result = self.chunker.chunk_text(text, "test_doc")
        
        # Should split the long paragraph and keep the short one
        self.assertGreater(result.total_chunks, 1)
        self.assertEqual(result.chunking_method, "semantic")
    
    def test_chunk_text_empty_paragraphs_filtered(self):
        """Test that empty paragraphs are filtered out."""
        text = "First paragraph.\n\n\n\nSecond paragraph.\n\n   \n\nThird paragraph."
        result = self.chunker.chunk_text(text, "test_doc")
        
        # Should only create chunks for non-empty paragraphs
        self.assertEqual(result.total_chunks, 3)
        for chunk in result.chunks:
            self.assertTrue(chunk.strip())
    
    def test_split_by_sentences_simple(self):
        """Test sentence splitting with simple text."""
        text = "First sentence. Second sentence. Third sentence."
        chunks_metadata = self.chunker._split_by_sentences(text, "test_doc", 0)
        
        # Should create chunks based on sentences
        self.assertGreater(len(chunks_metadata), 0)
        for metadata in chunks_metadata:
            self.assertEqual(metadata.source_document, "test_doc")
            self.assertEqual(metadata.chunk_method, "semantic")
    
    @patch('chunking_strategies.spacy.load')
    def test_split_by_sentences_with_spacy(self, mock_spacy_load):
        """Test sentence splitting with spaCy."""
        # Mock spaCy model
        mock_nlp = Mock()
        mock_doc = Mock()
        mock_sent1 = Mock()
        mock_sent1.text = "First sentence."
        mock_sent2 = Mock()
        mock_sent2.text = "Second sentence."
        mock_doc.sents = [mock_sent1, mock_sent2]
        mock_nlp.return_value = mock_doc
        mock_spacy_load.return_value = mock_nlp
        
        chunker = SemanticChunker()
        chunks_metadata = chunker._split_by_sentences("First sentence. Second sentence.", "test_doc", 0)
        
        self.assertEqual(len(chunks_metadata), 2)


class TestRecursiveChunker(unittest.TestCase):
    """Test cases for RecursiveChunker."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
    
    def test_initialization(self):
        """Test RecursiveChunker initialization."""
        self.assertEqual(self.chunker.chunk_size, 100)
        self.assertEqual(self.chunker.chunk_overlap, 10)
        self.assertIsNotNone(self.chunker.text_splitter)
    
    def test_chunk_text_simple(self):
        """Test chunking with simple text."""
        text = "This is a simple text for testing recursive chunking."
        result = self.chunker.chunk_text(text, "test_doc")
        
        self.assertGreater(result.total_chunks, 0)
        self.assertEqual(result.chunking_method, "recursive")
        self.assertEqual(len(result.chunks), len(result.metadata))
    
    def test_chunk_text_with_paragraphs(self):
        """Test chunking with text containing paragraphs."""
        text = "First paragraph with some content.\n\nSecond paragraph with more content.\n\nThird paragraph."
        result = self.chunker.chunk_text(text, "test_doc")
        
        self.assertGreater(result.total_chunks, 0)
        self.assertEqual(result.chunking_method, "recursive")
    
    def test_chunk_text_metadata_creation(self):
        """Test that chunk metadata is created correctly."""
        text = "This is a test text for metadata verification in recursive chunking."
        result = self.chunker.chunk_text(text, "test_doc")
        
        self.assertEqual(len(result.metadata), len(result.chunks))
        
        for i, metadata in enumerate(result.metadata):
            self.assertEqual(metadata.chunk_index, i)
            self.assertEqual(metadata.source_document, "test_doc")
            self.assertEqual(metadata.chunk_method, "recursive")
            self.assertEqual(metadata.char_count, len(result.chunks[i]))
            self.assertEqual(metadata.word_count, len(result.chunks[i].split()))


class TestChunkingManager(unittest.TestCase):
    """Test cases for ChunkingManager."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.manager = ChunkingManager()
    
    def test_initialization(self):
        """Test ChunkingManager initialization."""
        self.assertIn("fixed_length", self.manager.chunkers)
        self.assertIn("semantic", self.manager.chunkers)
        self.assertIn("recursive", self.manager.chunkers)
        
        self.assertIsInstance(self.manager.chunkers["fixed_length"], FixedLengthChunker)
        self.assertIsInstance(self.manager.chunkers["semantic"], SemanticChunker)
        self.assertIsInstance(self.manager.chunkers["recursive"], RecursiveChunker)
    
    def test_chunk_text_fixed_length(self):
        """Test chunking with fixed length method."""
        text = "This is a test text for fixed length chunking."
        result = self.manager.chunk_text(text, "fixed_length", "test_doc")
        
        self.assertEqual(result.chunking_method, "fixed_length")
        self.assertGreater(result.total_chunks, 0)
    
    def test_chunk_text_semantic(self):
        """Test chunking with semantic method."""
        text = "First paragraph.\n\nSecond paragraph."
        result = self.manager.chunk_text(text, "semantic", "test_doc")
        
        self.assertEqual(result.chunking_method, "semantic")
        self.assertGreater(result.total_chunks, 0)
    
    def test_chunk_text_recursive(self):
        """Test chunking with recursive method."""
        text = "This is a test text for recursive chunking."
        result = self.manager.chunk_text(text, "recursive", "test_doc")
        
        self.assertEqual(result.chunking_method, "recursive")
        self.assertGreater(result.total_chunks, 0)
    
    def test_chunk_text_unsupported_method(self):
        """Test chunking with unsupported method."""
        text = "Test text"
        
        with self.assertRaises(ValueError) as context:
            self.manager.chunk_text(text, "unsupported_method", "test_doc")
        
        self.assertIn("Unsupported chunking method", str(context.exception))
    
    def test_chunk_text_with_custom_params(self):
        """Test chunking with custom parameters."""
        text = "This is a test text for custom parameter testing."
        result = self.manager.chunk_text(
            text, 
            "fixed_length", 
            "test_doc",
            chunk_size=20,
            overlap=5
        )
        
        self.assertEqual(result.chunking_method, "fixed_length")
        # With chunk_size=20, we should get more chunks
        self.assertGreater(result.total_chunks, 1)
    
    def test_compare_methods(self):
        """Test comparing all chunking methods."""
        text = "This is a test text for comparing different chunking methods."
        results = self.manager.compare_methods(text, "test_doc")
        
        self.assertIn("fixed_length", results)
        self.assertIn("semantic", results)
        self.assertIn("recursive", results)
        
        # All methods should produce results
        for method, result in results.items():
            self.assertIsNotNone(result)
            self.assertEqual(result.chunking_method, method)
            self.assertGreater(result.total_chunks, 0)
    
    def test_save_chunking_results(self):
        """Test saving chunking results to files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "chunking_results"
            
            # Create sample results
            text = "Test text for saving results."
            results = self.manager.compare_methods(text, "test_doc")
            
            # Save results
            self.manager.save_chunking_results(results, output_dir)
            
            # Check that files were created
            self.assertTrue(output_dir.exists())
            
            # Check for chunk files
            for method in ["fixed_length", "semantic", "recursive"]:
                chunks_file = output_dir / f"chunks_{method}.txt"
                metadata_file = output_dir / f"metadata_{method}.json"
                
                self.assertTrue(chunks_file.exists())
                self.assertTrue(metadata_file.exists())
                
                # Check that chunk files have content
                with open(chunks_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    self.assertGreater(len(content), 0)


class TestIntegration(unittest.TestCase):
    """Integration tests for the chunking system."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.manager = ChunkingManager()
        self.sample_text = """
        Machine learning is a subset of artificial intelligence that focuses on algorithms and statistical models.
        These algorithms enable computer systems to improve their performance on a specific task through experience.
        
        Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers.
        These networks can learn complex patterns in data and have achieved remarkable success in various domains.
        
        Natural language processing combines computational linguistics with machine learning to help computers understand human language.
        It involves tasks like text classification, sentiment analysis, and language translation.
        """
    
    def test_full_chunking_workflow(self):
        """Test the complete chunking workflow."""
        # Test all methods
        results = self.manager.compare_methods(self.sample_text, "integration_test")
        
        # Verify all methods worked
        for method, result in results.items():
            self.assertIsNotNone(result)
            self.assertGreater(result.total_chunks, 0)
            self.assertGreater(result.total_characters, 0)
            self.assertGreater(result.total_words, 0)
            self.assertGreater(result.processing_time, 0)
            
            # Verify metadata consistency
            self.assertEqual(len(result.chunks), len(result.metadata))
            self.assertEqual(result.total_chunks, len(result.chunks))
    
    def test_chunking_consistency(self):
        """Test that chunking produces consistent results."""
        # Run the same text multiple times
        results1 = self.manager.chunk_text(self.sample_text, "recursive", "test1")
        results2 = self.manager.chunk_text(self.sample_text, "recursive", "test2")
        
        # Results should be identical (except for source_document)
        self.assertEqual(len(results1.chunks), len(results2.chunks))
        self.assertEqual(results1.chunks, results2.chunks)
        self.assertEqual(results1.total_chunks, results2.total_chunks)
        self.assertEqual(results1.total_characters, results2.total_characters)
    
    def test_error_handling_robustness(self):
        """Test error handling with various edge cases."""
        # Test with very short text
        short_text = "Hi"
        try:
            result = self.manager.chunk_text(short_text, "recursive", "short_test")
            # Should either work or raise a clear error
        except ValueError as e:
            self.assertIn("too short", str(e).lower())
        
        # Test with very long text
        long_text = "A" * 100000  # 100k characters
        result = self.manager.chunk_text(long_text, "recursive", "long_test")
        self.assertGreater(result.total_chunks, 0)


# Pytest fixtures for more advanced testing
@pytest.fixture
def sample_chunking_manager():
    """Fixture providing a sample ChunkingManager instance."""
    return ChunkingManager()


@pytest.fixture
def sample_text():
    """Fixture providing sample text for testing."""
    return """
    This is a sample text for testing chunking strategies.
    It contains multiple sentences and paragraphs to test different chunking methods.
    
    The text is designed to be long enough to require chunking but not so long
    that it becomes unwieldy for testing purposes.
    """


def test_manager_with_pytest(sample_chunking_manager, sample_text):
    """Test ChunkingManager using pytest."""
    result = sample_chunking_manager.chunk_text(sample_text, "recursive", "pytest_test")
    assert result is not None
    assert result.total_chunks > 0
    assert result.chunking_method == "recursive"


def test_chunking_consistency_pytest(sample_chunking_manager, sample_text):
    """Test chunking consistency using pytest."""
    result1 = sample_chunking_manager.chunk_text(sample_text, "fixed_length", "test1")
    result2 = sample_chunking_manager.chunk_text(sample_text, "fixed_length", "test2")
    
    assert len(result1.chunks) == len(result2.chunks)
    assert result1.chunks == result2.chunks


if __name__ == "__main__":
    # Run the unit tests
    unittest.main(verbosity=2)
