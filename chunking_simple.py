"""
Simple Chunking Strategies Module - Minimal version for testing
"""
import re
from typing import List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleChunker:
    """
    A simple chunker with three basic strategies for testing purposes.
    """
    
    def __init__(self):
        """Initialize the simple chunker."""
        logger.info("SimpleChunker initialized.")
    
    def fixed_length_chunking(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """
        Split text into chunks of fixed character length with overlap.
        
        Args:
            text (str): Input text to chunk
            chunk_size (int): Size of each chunk in characters
            overlap (int): Number of characters to overlap between chunks
            
        Returns:
            List[str]: List of text chunks
        """
        if not text or chunk_size <= 0:
            return []
        
        if overlap >= chunk_size:
            overlap = chunk_size - 1 if chunk_size > 1 else 0
        
        chunks = []
        start = 0
        text_length = len(text)
        
        logger.info(f"Fixed-length chunking: {chunk_size} chars, {overlap} overlap")
        
        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - overlap
            if start >= text_length:
                break
        
        logger.info(f"Generated {len(chunks)} fixed-length chunks")
        return chunks
    
    def semantic_chunking(self, text: str, max_chunk_size: int) -> List[str]:
        """
        Split text into semantically coherent chunks.
        
        Args:
            text (str): Input text to chunk
            max_chunk_size (int): Maximum size of each chunk
            
        Returns:
            List[str]: List of text chunks
        """
        if not text or max_chunk_size <= 0:
            return []
        
        logger.info(f"Semantic chunking: max {max_chunk_size} chars")
        
        chunks = []
        
        # Split by paragraphs first
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        for paragraph in paragraphs:
            if len(paragraph) <= max_chunk_size:
                chunks.append(paragraph)
            else:
                # Split by sentences if paragraph is too long
                sentences = re.split(r'(?<=[.!?])\s+', paragraph)
                current_chunk = ""
                
                for sentence in sentences:
                    if len(current_chunk + " " + sentence) <= max_chunk_size:
                        current_chunk += (" " + sentence) if current_chunk else sentence
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence
                
                if current_chunk:
                    chunks.append(current_chunk.strip())
        
        logger.info(f"Generated {len(chunks)} semantic chunks")
        return chunks
    
    def recursive_character_chunking(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """
        Split text using recursive character splitting (ultra-simple version).
        
        Args:
            text (str): Input text to chunk
            chunk_size (int): Target chunk size
            overlap (int): Overlap between chunks
            
        Returns:
            List[str]: List of text chunks
        """
        if not text or chunk_size <= 0:
            return []
        
        if overlap >= chunk_size:
            overlap = chunk_size - 1 if chunk_size > 1 else 0
        
        logger.info(f"Recursive chunking: {chunk_size} chars, {overlap} overlap")
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = min(start + chunk_size, text_length)
            
            # Try to find a good break point (but don't get stuck)
            if end < text_length:
                # Look for sentence endings within the last 100 chars of the chunk
                search_start = max(start, end - 100)
                for break_char in ['. ', '! ', '? ']:
                    break_point = text.rfind(break_char, search_start, end)
                    if break_point > start:
                        end = break_point + 1
                        break
                else:
                    # Look for paragraph breaks
                    break_point = text.rfind('\n\n', search_start, end)
                    if break_point > start:
                        end = break_point
                    else:
                        # Look for line breaks
                        break_point = text.rfind('\n', search_start, end)
                        if break_point > start:
                            end = break_point
                        else:
                            # Look for spaces
                            break_point = text.rfind(' ', search_start, end)
                            if break_point > start:
                                end = break_point
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap - ensure we always make progress
            new_start = end - overlap
            if new_start <= start:
                new_start = start + 1  # Force progress to avoid infinite loop
            
            start = new_start
            
            # Safety check - if we're not making progress, break
            if start >= text_length:
                break
        
        logger.info(f"Generated {len(chunks)} recursive chunks")
        return chunks

if __name__ == "__main__":
    # Test the simple chunker
    chunker = SimpleChunker()
    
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
    
    print("Testing Simple Chunker...")
    print("=" * 50)
    
    # Test fixed length chunking
    fixed_chunks = chunker.fixed_length_chunking(sample_text, 100, 20)
    print(f"Fixed length: {len(fixed_chunks)} chunks")
    
    # Test semantic chunking
    semantic_chunks = chunker.semantic_chunking(sample_text, 200)
    print(f"Semantic: {len(semantic_chunks)} chunks")
    
    # Test recursive chunking
    recursive_chunks = chunker.recursive_character_chunking(sample_text, 150, 20)
    print(f"Recursive: {len(recursive_chunks)} chunks")
    
    print("\nSample chunks:")
    for i, chunk in enumerate(fixed_chunks[:2]):
        print(f"Fixed {i+1}: {chunk[:50]}...")
