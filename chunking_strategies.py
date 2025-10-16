"""
Chunking Strategies Module for EmbeddingGemma Pipeline

This module implements three different text chunking strategies for processing
large documents into smaller, manageable pieces suitable for embedding models.

The three strategies are:
1. Fixed Length Chunking: Splits text into chunks of fixed size with overlap
2. Semantic Chunking: Splits text at natural boundaries (paragraphs, sentences)
3. Recursive Character Splitting: Hierarchical splitting with multiple separators

Each strategy is designed to handle different types of content and use cases,
with comprehensive error handling and validation.

Author: AI Assistant
Date: 2024
"""

import re
import logging
from typing import List, Dict, Any, Optional, Union, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import spacy
import nltk
from langchain.text_splitter import RecursiveCharacterTextSplitter
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from config import (
    FIXED_CHUNKING,
    SEMANTIC_CHUNKING,
    RECURSIVE_CHUNKING,
    VALIDATION_CONFIG,
    PROCESSED_DATA_DIR
)

# Set up logging
logger = logging.getLogger(__name__)

# Set up rich console for better output formatting
console = Console()


@dataclass
class ChunkMetadata:
    """
    Metadata for a text chunk containing information about its source,
    position, and processing details.
    
    Attributes:
        chunk_id (str): Unique identifier for the chunk
        source_document (str): Source document identifier
        chunk_index (int): Index of the chunk within the document
        chunk_method (str): Method used to create the chunk
        start_position (int): Starting character position in original text
        end_position (int): Ending character position in original text
        char_count (int): Number of characters in the chunk
        word_count (int): Number of words in the chunk
        token_count (int): Estimated number of tokens in the chunk
        page_number (Optional[int]): Page number if applicable
        section_title (Optional[str]): Section title if applicable
    """
    chunk_id: str
    source_document: str
    chunk_index: int
    chunk_method: str
    start_position: int
    end_position: int
    char_count: int
    word_count: int
    token_count: int
    page_number: Optional[int] = None
    section_title: Optional[str] = None


@dataclass
class ChunkingResult:
    """
    Result of chunking operation containing chunks and metadata.
    
    Attributes:
        chunks (List[str]): List of text chunks
        metadata (List[ChunkMetadata]): Metadata for each chunk
        chunking_method (str): Method used for chunking
        total_chunks (int): Total number of chunks created
        total_characters (int): Total characters processed
        total_words (int): Total words processed
        processing_time (float): Time taken for processing in seconds
    """
    chunks: List[str]
    metadata: List[ChunkMetadata]
    chunking_method: str
    total_chunks: int
    total_characters: int
    total_words: int
    processing_time: float


class BaseChunker(ABC):
    """
    Abstract base class for all chunking strategies.
    
    This class defines the interface that all chunking strategies must implement,
    ensuring consistency across different chunking methods.
    """
    
    def __init__(self, method_name: str):
        """
        Initialize the base chunker.
        
        Args:
            method_name (str): Name of the chunking method
        """
        self.method_name = method_name
        self.logger = logging.getLogger(f"{__name__}.{method_name}")
    
    @abstractmethod
    def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
        """
        Chunk text using the specific strategy.
        
        Args:
            text (str): Text to chunk
            source_document (str): Source document identifier
            
        Returns:
            ChunkingResult: Result containing chunks and metadata
        """
        pass
    
    def _validate_input(self, text: str) -> None:
        """
        Validate input text for chunking.
        
        Args:
            text (str): Text to validate
            
        Raises:
            ValueError: If text is invalid
        """
        if not isinstance(text, str):
            raise ValueError("Text must be a string")
        
        if not text.strip():
            raise ValueError("Text cannot be empty or only whitespace")
        
        if len(text) < VALIDATION_CONFIG["min_chunk_length"]:
            raise ValueError(f"Text too short: {len(text)} characters (minimum: {VALIDATION_CONFIG['min_chunk_length']})")
        
        if len(text) > VALIDATION_CONFIG["max_chunk_length"]:
            raise ValueError(f"Text too long: {len(text)} characters (maximum: {VALIDATION_CONFIG['max_chunk_length']})")
    
    def _create_chunk_metadata(
        self,
        chunk: str,
        chunk_id: str,
        source_document: str,
        chunk_index: int,
        start_position: int,
        end_position: int,
        page_number: Optional[int] = None,
        section_title: Optional[str] = None
    ) -> ChunkMetadata:
        """
        Create metadata for a chunk.
        
        Args:
            chunk (str): The text chunk
            chunk_id (str): Unique identifier for the chunk
            source_document (str): Source document identifier
            chunk_index (int): Index of the chunk
            start_position (int): Starting position in original text
            end_position (int): Ending position in original text
            page_number (Optional[int]): Page number if applicable
            section_title (Optional[str]): Section title if applicable
            
        Returns:
            ChunkMetadata: Metadata for the chunk
        """
        return ChunkMetadata(
            chunk_id=chunk_id,
            source_document=source_document,
            chunk_index=chunk_index,
            chunk_method=self.method_name,
            start_position=start_position,
            end_position=end_position,
            char_count=len(chunk),
            word_count=len(chunk.split()),
            token_count=self._estimate_token_count(chunk),
            page_number=page_number,
            section_title=section_title
        )
    
    def _estimate_token_count(self, text: str) -> int:
        """
        Estimate the number of tokens in text (rough approximation).
        
        Args:
            text (str): Text to estimate tokens for
            
        Returns:
            int: Estimated number of tokens
        """
        # Rough estimation: 1 token ≈ 4 characters for English text
        return len(text) // 4


class FixedLengthChunker(BaseChunker):
    """
    Fixed length chunking strategy that splits text into chunks of a fixed size
    with overlapping regions to maintain context between chunks.
    
    This method is useful when you need consistent chunk sizes and want to
    preserve context across chunk boundaries through overlap.
    """
    
    def __init__(self, chunk_size: int = None, overlap: int = None):
        """
        Initialize the fixed length chunker.
        
        Args:
            chunk_size (int, optional): Size of each chunk in characters.
                Defaults to value from config.
            overlap (int, optional): Number of overlapping characters.
                Defaults to value from config.
        """
        super().__init__("fixed_length")
        
        self.chunk_size = chunk_size or FIXED_CHUNKING["chunk_size"]
        self.overlap = overlap or FIXED_CHUNKING["chunk_overlap"]
        
        # Validate parameters
        self._validate_parameters()
        
        self.logger.info(f"Initialized FixedLengthChunker: chunk_size={self.chunk_size}, overlap={self.overlap}")
    
    def _validate_parameters(self) -> None:
        """Validate chunking parameters."""
        if self.chunk_size <= 0:
            raise ValueError("Chunk size must be positive")
        
        if self.overlap < 0:
            raise ValueError("Overlap cannot be negative")
        
        if self.overlap >= self.chunk_size:
            raise ValueError("Overlap must be less than chunk size")
    
    def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
        """
        Chunk text using fixed length strategy with overlap.
        
        Args:
            text (str): Text to chunk
            source_document (str): Source document identifier
            
        Returns:
            ChunkingResult: Result containing chunks and metadata
        """
        import time
        start_time = time.time()
        
        # Validate input
        self._validate_input(text)
        
        self.logger.info(f"Starting fixed length chunking for document: {source_document}")
        
        chunks = []
        metadata_list = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            # Calculate end position for this chunk
            end = start + self.chunk_size
            
            # Extract the chunk
            chunk = text[start:end]
            
            # Only add non-empty chunks
            if chunk.strip():
                chunk_id = f"{source_document}_chunk_{chunk_index:04d}"
                
                # Create metadata
                chunk_metadata = self._create_chunk_metadata(
                    chunk=chunk,
                    chunk_id=chunk_id,
                    source_document=source_document,
                    chunk_index=chunk_index,
                    start_position=start,
                    end_position=end
                )
                
                chunks.append(chunk)
                metadata_list.append(chunk_metadata)
                chunk_index += 1
            
            # Move start position forward, accounting for overlap
            start = end - self.overlap
            
            # Prevent infinite loop if overlap is too large
            if self.overlap >= self.chunk_size:
                start += 1
        
        processing_time = time.time() - start_time
        
        self.logger.info(f"Fixed length chunking completed: {len(chunks)} chunks in {processing_time:.2f}s")
        
        return ChunkingResult(
            chunks=chunks,
            metadata=metadata_list,
            chunking_method=self.method_name,
            total_chunks=len(chunks),
            total_characters=len(text),
            total_words=len(text.split()),
            processing_time=processing_time
        )


class SemanticChunker(BaseChunker):
    """
    Semantic chunking strategy that splits text at natural boundaries
    like paragraphs, sentences, or other semantic units.
    
    This method tries to maintain semantic coherence within each chunk
    by respecting natural text boundaries.
    """
    
    def __init__(self, max_chunk_size: int = None, chunk_overlap: int = None):
        """
        Initialize the semantic chunker.
        
        Args:
            max_chunk_size (int, optional): Maximum chunk size in characters.
                Defaults to value from config.
            chunk_overlap (int, optional): Overlap between chunks.
                Defaults to value from config.
        """
        super().__init__("semantic")
        
        self.max_chunk_size = max_chunk_size or SEMANTIC_CHUNKING["chunk_size"]
        self.chunk_overlap = chunk_overlap or SEMANTIC_CHUNKING["chunk_overlap"]
        self.min_chunk_size = SEMANTIC_CHUNKING["min_chunk_size"]
        self.separators = SEMANTIC_CHUNKING["separators"]
        
        # Initialize NLP models for better sentence splitting
        self._initialize_nlp_models()
        
        self.logger.info(f"Initialized SemanticChunker: max_size={self.max_chunk_size}, overlap={self.chunk_overlap}")
    
    def _initialize_nlp_models(self) -> None:
        """Initialize NLP models for sentence tokenization."""
        try:
            # Try to load spaCy model
            self.nlp = spacy.load("en_core_web_sm")
            self.use_spacy = True
            self.logger.info("Loaded spaCy model for sentence tokenization")
        except OSError:
            # Fall back to NLTK
            try:
                nltk.download('punkt', quiet=True)
                self.nlp = None
                self.use_spacy = False
                self.logger.info("Using NLTK for sentence tokenization")
            except Exception as e:
                self.logger.warning(f"Could not initialize NLP models: {e}. Using simple splitting.")
                self.nlp = None
                self.use_spacy = False
    
    def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
        """
        Chunk text using semantic boundaries.
        
        Args:
            text (str): Text to chunk
            source_document (str): Source document identifier
            
        Returns:
            ChunkingResult: Result containing chunks and metadata
        """
        import time
        start_time = time.time()
        
        # Validate input
        self._validate_input(text)
        
        self.logger.info(f"Starting semantic chunking for document: {source_document}")
        
        chunks = []
        metadata_list = []
        chunk_index = 0
        
        # First, try to split by paragraphs (double newlines)
        paragraphs = text.split('\n\n')
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # If paragraph is small enough, use it as-is
            if len(paragraph) <= self.max_chunk_size:
                chunk_id = f"{source_document}_chunk_{chunk_index:04d}"
                
                chunk_metadata = self._create_chunk_metadata(
                    chunk=paragraph,
                    chunk_id=chunk_id,
                    source_document=source_document,
                    chunk_index=chunk_index,
                    start_position=text.find(paragraph),
                    end_position=text.find(paragraph) + len(paragraph)
                )
                
                chunks.append(paragraph)
                metadata_list.append(chunk_metadata)
                chunk_index += 1
            else:
                # If paragraph is too large, split by sentences
                sentence_chunks = self._split_by_sentences(paragraph, source_document, chunk_index)
                chunks.extend([chunk.chunk for chunk in sentence_chunks])
                metadata_list.extend(sentence_chunks)
                chunk_index += len(sentence_chunks)
        
        processing_time = time.time() - start_time
        
        self.logger.info(f"Semantic chunking completed: {len(chunks)} chunks in {processing_time:.2f}s")
        
        return ChunkingResult(
            chunks=chunks,
            metadata=metadata_list,
            chunking_method=self.method_name,
            total_chunks=len(chunks),
            total_characters=len(text),
            total_words=len(text.split()),
            processing_time=processing_time
        )
    
    def _split_by_sentences(self, text: str, source_document: str, start_index: int) -> List[ChunkMetadata]:
        """
        Split text by sentences and create chunks.
        
        Args:
            text (str): Text to split
            source_document (str): Source document identifier
            start_index (int): Starting chunk index
            
        Returns:
            List[ChunkMetadata]: List of chunk metadata
        """
        # Split by sentences using available NLP model
        if self.use_spacy and self.nlp:
            sentences = [sent.text for sent in self.nlp(text).sents]
        else:
            # Fall back to simple sentence splitting
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks_metadata = []
        current_chunk = ""
        chunk_index = start_index
        
        for sentence in sentences:
            # If adding this sentence would exceed max size, save current chunk
            if len(current_chunk) + len(sentence) > self.max_chunk_size and current_chunk:
                chunk_id = f"{source_document}_chunk_{chunk_index:04d}"
                
                chunk_metadata = self._create_chunk_metadata(
                    chunk=current_chunk.strip(),
                    chunk_id=chunk_id,
                    source_document=source_document,
                    chunk_index=chunk_index,
                    start_position=text.find(current_chunk),
                    end_position=text.find(current_chunk) + len(current_chunk)
                )
                
                chunks_metadata.append(chunk_metadata)
                current_chunk = sentence
                chunk_index += 1
            else:
                # Add sentence to current chunk
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
        
        # Add the last chunk if it has content
        if current_chunk.strip():
            chunk_id = f"{source_document}_chunk_{chunk_index:04d}"
            
            chunk_metadata = self._create_chunk_metadata(
                chunk=current_chunk.strip(),
                chunk_id=chunk_id,
                source_document=source_document,
                chunk_index=chunk_index,
                start_position=text.find(current_chunk),
                end_position=text.find(current_chunk) + len(current_chunk)
            )
            
            chunks_metadata.append(chunk_metadata)
        
        return chunks_metadata


class RecursiveChunker(BaseChunker):
    """
    Recursive character splitting strategy that uses a hierarchical approach
    to splitting text with multiple separators in order of preference.
    
    This method tries different separators in order, falling back to smaller
    separators if chunks are still too large.
    """
    
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        """
        Initialize the recursive chunker.
        
        Args:
            chunk_size (int, optional): Target chunk size in characters.
                Defaults to value from config.
            chunk_overlap (int, optional): Overlap between chunks.
                Defaults to value from config.
        """
        super().__init__("recursive")
        
        self.chunk_size = chunk_size or RECURSIVE_CHUNKING["chunk_size"]
        self.chunk_overlap = chunk_overlap or RECURSIVE_CHUNKING["chunk_overlap"]
        self.separators = RECURSIVE_CHUNKING["separators"]
        self.min_chunk_size = RECURSIVE_CHUNKING["min_chunk_size"]
        
        # Initialize LangChain's RecursiveCharacterTextSplitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False
        )
        
        self.logger.info(f"Initialized RecursiveChunker: chunk_size={self.chunk_size}, overlap={self.chunk_overlap}")
    
    def chunk_text(self, text: str, source_document: str = "unknown") -> ChunkingResult:
        """
        Chunk text using recursive character splitting.
        
        Args:
            text (str): Text to chunk
            source_document (str): Source document identifier
            
        Returns:
            ChunkingResult: Result containing chunks and metadata
        """
        import time
        start_time = time.time()
        
        # Validate input
        self._validate_input(text)
        
        self.logger.info(f"Starting recursive chunking for document: {source_document}")
        
        # Use LangChain's recursive splitter
        chunks = self.text_splitter.split_text(text)
        
        # Create metadata for each chunk
        metadata_list = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"{source_document}_chunk_{i:04d}"
            
            # Find position in original text
            start_pos = text.find(chunk)
            end_pos = start_pos + len(chunk) if start_pos != -1 else 0
            
            chunk_metadata = self._create_chunk_metadata(
                chunk=chunk,
                chunk_id=chunk_id,
                source_document=source_document,
                chunk_index=i,
                start_position=start_pos,
                end_position=end_pos
            )
            
            metadata_list.append(chunk_metadata)
        
        processing_time = time.time() - start_time
        
        self.logger.info(f"Recursive chunking completed: {len(chunks)} chunks in {processing_time:.2f}s")
        
        return ChunkingResult(
            chunks=chunks,
            metadata=metadata_list,
            chunking_method=self.method_name,
            total_chunks=len(chunks),
            total_characters=len(text),
            total_words=len(text.split()),
            processing_time=processing_time
        )


class ChunkingManager:
    """
    Manager class that provides a unified interface for all chunking strategies
    and allows easy switching between different methods.
    """
    
    def __init__(self):
        """Initialize the chunking manager."""
        self.chunkers = {
            "fixed_length": FixedLengthChunker(),
            "semantic": SemanticChunker(),
            "recursive": RecursiveChunker()
        }
        self.logger = logging.getLogger(f"{__name__}.ChunkingManager")
    
    def chunk_text(
        self,
        text: str,
        method: str = "recursive",
        source_document: str = "unknown",
        **kwargs
    ) -> ChunkingResult:
        """
        Chunk text using the specified method.
        
        Args:
            text (str): Text to chunk
            method (str): Chunking method to use ("fixed_length", "semantic", "recursive")
            source_document (str): Source document identifier
            **kwargs: Additional arguments for the chunker
            
        Returns:
            ChunkingResult: Result containing chunks and metadata
            
        Raises:
            ValueError: If method is not supported
        """
        if method not in self.chunkers:
            raise ValueError(f"Unsupported chunking method: {method}. Available: {list(self.chunkers.keys())}")
        
        self.logger.info(f"Chunking text using method: {method}")
        
        # Get the appropriate chunker
        chunker = self.chunkers[method]
        
        # Apply any custom parameters
        if kwargs:
            # Create a new chunker instance with custom parameters
            if method == "fixed_length":
                chunker = FixedLengthChunker(
                    chunk_size=kwargs.get("chunk_size"),
                    overlap=kwargs.get("overlap")
                )
            elif method == "semantic":
                chunker = SemanticChunker(
                    max_chunk_size=kwargs.get("max_chunk_size"),
                    chunk_overlap=kwargs.get("chunk_overlap")
                )
            elif method == "recursive":
                chunker = RecursiveChunker(
                    chunk_size=kwargs.get("chunk_size"),
                    chunk_overlap=kwargs.get("chunk_overlap")
                )
        
        return chunker.chunk_text(text, source_document)
    
    def compare_methods(self, text: str, source_document: str = "unknown") -> Dict[str, ChunkingResult]:
        """
        Compare all chunking methods on the same text.
        
        Args:
            text (str): Text to chunk
            source_document (str): Source document identifier
            
        Returns:
            Dict[str, ChunkingResult]: Results for each method
        """
        results = {}
        
        for method_name in self.chunkers.keys():
            try:
                result = self.chunk_text(text, method_name, source_document)
                results[method_name] = result
                self.logger.info(f"Method {method_name}: {result.total_chunks} chunks in {result.processing_time:.2f}s")
            except Exception as e:
                self.logger.error(f"Error with method {method_name}: {e}")
                results[method_name] = None
        
        return results
    
    def save_chunking_results(self, results: Dict[str, ChunkingResult], output_dir: Path) -> None:
        """
        Save chunking results to files.
        
        Args:
            results (Dict[str, ChunkingResult]): Results to save
            output_dir (Path): Directory to save results to
        """
        import json
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for method_name, result in results.items():
            if result is None:
                continue
            
            # Save chunks
            chunks_file = output_dir / f"chunks_{method_name}.txt"
            with open(chunks_file, 'w', encoding='utf-8') as f:
                for i, chunk in enumerate(result.chunks):
                    f.write(f"=== Chunk {i+1} ===\n")
                    f.write(chunk)
                    f.write("\n\n")
            
            # Save metadata
            metadata_file = output_dir / f"metadata_{method_name}.json"
            metadata_data = {
                "chunking_method": result.chunking_method,
                "total_chunks": result.total_chunks,
                "total_characters": result.total_characters,
                "total_words": result.total_words,
                "processing_time": result.processing_time,
                "chunks": [
                    {
                        "chunk_id": meta.chunk_id,
                        "source_document": meta.source_document,
                        "chunk_index": meta.chunk_index,
                        "start_position": meta.start_position,
                        "end_position": meta.end_position,
                        "char_count": meta.char_count,
                        "word_count": meta.word_count,
                        "token_count": meta.token_count,
                        "page_number": meta.page_number,
                        "section_title": meta.section_title
                    }
                    for meta in result.metadata
                ]
            }
            
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Saved results for method {method_name} to {output_dir}")


def main():
    """
    Main function to demonstrate chunking strategies.
    This function can be used for testing and as an example of how to use the chunking classes.
    """
    console.print("🔧 Chunking Strategies Module - Demonstration", style="bold blue")
    
    # Sample text for demonstration
    sample_text = """
    Machine learning is a subset of artificial intelligence that focuses on algorithms and statistical models. 
    These algorithms enable computer systems to improve their performance on a specific task through experience.
    
    Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers. 
    These networks can learn complex patterns in data and have achieved remarkable success in various domains.
    
    Natural language processing combines computational linguistics with machine learning to help computers understand human language. 
    It involves tasks like text classification, sentiment analysis, and language translation.
    
    Computer vision enables machines to interpret and understand visual information from the world. 
    It includes tasks like image recognition, object detection, and scene understanding.
    """
    
    # Initialize chunking manager
    manager = ChunkingManager()
    
    console.print(f"📝 Sample text length: {len(sample_text)} characters, {len(sample_text.split())} words")
    
    # Compare all methods
    console.print("\n🔄 Comparing all chunking methods...")
    results = manager.compare_methods(sample_text, "sample_document")
    
    # Display results
    for method_name, result in results.items():
        if result is not None:
            console.print(f"\n📊 {method_name.upper()} Method:")
            console.print(f"  Chunks: {result.total_chunks}")
            console.print(f"  Processing time: {result.processing_time:.3f}s")
            console.print(f"  Average chunk size: {result.total_characters // result.total_chunks} chars")
            
            # Show first chunk as example
            if result.chunks:
                console.print(f"  First chunk: {result.chunks[0][:100]}...")
    
    # Save results
    output_dir = PROCESSED_DATA_DIR / "chunking_demo"
    manager.save_chunking_results(results, output_dir)
    console.print(f"\n💾 Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
