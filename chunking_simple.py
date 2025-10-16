"""
Simple Chunking Strategies Module - Educational Version for Undergraduate Learning

This module demonstrates how to split long text into smaller, manageable pieces called "chunks".
Text chunking is essential for machine learning because most AI models have limits on how much
text they can process at once.

Key Concepts Covered:
1. Text Chunking: Why we need to split text and different strategies for doing it
2. String Manipulation: Working with text data in Python
3. Regular Expressions: Pattern matching for finding natural break points
4. List Comprehensions: Creating lists efficiently
5. Algorithm Design: Different approaches to solving the same problem

Three Chunking Strategies Demonstrated:
1. Fixed-Length Chunking: Split text into chunks of exactly the same size
2. Semantic Chunking: Split at natural boundaries (paragraphs, sentences)
3. Recursive Chunking: Try multiple break points in order of preference

Author: Educational Module for USNA Embedding Model Project
"""

# Import statements with educational comments
import re  # Regular expressions - powerful pattern matching for text
           # We use this to find sentence endings and other natural break points

from typing import List  # Type hints - tells us this function returns a list of strings
                        # This helps catch errors and makes code easier to understand

import logging  # For recording what our program is doing
               # Helps with debugging and monitoring progress

# Configure logging - set up how we want to record program activity
logging.basicConfig(
    level=logging.INFO,  # Show INFO level messages and above
    format='%(asctime)s - %(levelname)s - %(message)s'  # Format: "2024-01-15 10:30:45 - INFO - Message"
)
logger = logging.getLogger(__name__)  # Create a logger for this module

class SimpleChunker:
    """
    A simple text chunker with three different strategies for splitting text.
    
    This class demonstrates different approaches to text chunking:
    1. Fixed-Length: Every chunk is exactly the same size (except possibly the last one)
    2. Semantic: Chunks respect natural boundaries like paragraphs and sentences
    3. Recursive: Tries multiple break points in order of preference
    
    Why do we need chunking?
    - AI models have limits on input length (e.g., 512 tokens)
    - Long documents need to be split into manageable pieces
    - Overlap helps maintain context between chunks
    """
    
    def __init__(self):
        """
        Initialize the chunker.
        
        This method sets up the chunker and logs that it's ready to use.
        """
        logger.info("SimpleChunker initialized.")
    
    def fixed_length_chunking(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """
        Split text into chunks of exactly the same character length with overlap.
        
        This is the simplest chunking strategy. It cuts text at fixed positions
        regardless of word or sentence boundaries. This can sometimes cut words
        in half, but it's very predictable and fast.
        
        Visual Example:
        Original: "The quick brown fox jumps over the lazy dog."
        Chunk size: 10, Overlap: 3
        
        Chunk 1: "The quick " (positions 0-9)
        Chunk 2: "ck brown f" (positions 7-16, overlaps 3 chars with previous)
        Chunk 3: "wn fox jum" (positions 14-23, overlaps 3 chars with previous)
        
        Args:
            text (str): The text we want to split into chunks
            chunk_size (int): How many characters each chunk should have
            overlap (int): How many characters should overlap between consecutive chunks
                          This helps maintain context between chunks
            
        Returns:
            List[str]: A list of text chunks, each approximately chunk_size characters long
            
        Example:
            chunker = SimpleChunker()
            chunks = chunker.fixed_length_chunking("Hello world!", 5, 2)
            # Result: ["Hello", "lo wo", "world!"]
        """
        # Input validation - check if we have valid inputs
        if not text or chunk_size <= 0:
            return []  # Return empty list if inputs are invalid
        
        # Prevent overlap from being too large (would cause infinite loops)
        if overlap >= chunk_size:
            overlap = chunk_size - 1 if chunk_size > 1 else 0
        
        # Initialize variables for our chunking algorithm
        chunks = []  # List to store our resulting chunks
        start = 0    # Starting position in the text
        text_length = len(text)  # Total length of the input text
        
        logger.info(f"Fixed-length chunking: {chunk_size} chars, {overlap} overlap")
        
        # Main chunking loop - continue until we've processed all text
        while start < text_length:
            # Calculate the end position for this chunk
            end = start + chunk_size
            
            # Extract the chunk and clean it (remove leading/trailing whitespace)
            chunk = text[start:end].strip()
            
            # Only add non-empty chunks to our list
            if chunk:
                chunks.append(chunk)
            
            # Move the start position for the next chunk
            # We subtract overlap to create overlapping chunks
            start = end - overlap
            
            # Safety check - make sure we don't get stuck in an infinite loop
            if start >= text_length:
                break
        
        logger.info(f"Generated {len(chunks)} fixed-length chunks")
        return chunks
    
    def semantic_chunking(self, text: str, max_chunk_size: int) -> List[str]:
        """
        Split text into semantically coherent chunks that respect natural boundaries.
        
        This method tries to keep related content together by splitting at natural
        boundaries like paragraphs and sentences. This produces more meaningful chunks
        than fixed-length chunking, but chunks may vary in size.
        
        Strategy:
        1. First, split by paragraphs (double newlines)
        2. If a paragraph is too long, split by sentences
        3. If a sentence is too long, keep it as-is (better than cutting mid-sentence)
        
        Visual Example:
        Original: "First paragraph.\n\nSecond paragraph with multiple sentences. This is another sentence."
        Max size: 50 characters
        
        Chunk 1: "First paragraph." (complete paragraph, under limit)
        Chunk 2: "Second paragraph with multiple sentences." (complete sentence, under limit)
        Chunk 3: "This is another sentence." (complete sentence, under limit)
        
        Args:
            text (str): The text we want to split into chunks
            max_chunk_size (int): Maximum number of characters allowed in each chunk
            
        Returns:
            List[str]: A list of text chunks that respect natural boundaries
            
        Example:
            chunker = SimpleChunker()
            chunks = chunker.semantic_chunking("Hello world!\n\nHow are you?", 20)
            # Result: ["Hello world!", "How are you?"]
        """
        # Input validation
        if not text or max_chunk_size <= 0:
            return []
        
        logger.info(f"Semantic chunking: max {max_chunk_size} chars")
        
        chunks = []  # List to store our resulting chunks
        
        # Step 1: Split by paragraphs first
        # text.split('\n\n') splits on double newlines (paragraph breaks)
        # [p.strip() for p in ...] removes whitespace from each paragraph
        # if p.strip() ensures we only keep non-empty paragraphs
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        # Step 2: Process each paragraph
        for paragraph in paragraphs:
            # If the paragraph fits within our size limit, keep it as one chunk
            if len(paragraph) <= max_chunk_size:
                chunks.append(paragraph)
            else:
                # Step 3: Paragraph is too long, split by sentences
                # This regular expression finds sentence endings followed by whitespace
                # (?<=[.!?]) is a "positive lookbehind" - matches . ! or ? but doesn't include them in the split
                # \s+ matches one or more whitespace characters
                sentences = re.split(r'(?<=[.!?])\s+', paragraph)
                current_chunk = ""  # Build up chunks from sentences
                
                # Step 4: Combine sentences into chunks
                for sentence in sentences:
                    # Check if adding this sentence would exceed our size limit
                    if len(current_chunk + " " + sentence) <= max_chunk_size:
                        # Add the sentence to the current chunk
                        # Use conditional to avoid adding space at the beginning
                        current_chunk += (" " + sentence) if current_chunk else sentence
                    else:
                        # Current chunk is full, save it and start a new one
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence  # Start new chunk with this sentence
                
                # Don't forget the last chunk if it has content
                if current_chunk:
                    chunks.append(current_chunk.strip())
        
        logger.info(f"Generated {len(chunks)} semantic chunks")
        return chunks
    
    def recursive_character_chunking(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """
        Split text using recursive character splitting with intelligent break points.
        
        This method tries to find the best place to break text by looking for natural
        boundaries in order of preference. It's called "recursive" because it tries
        multiple strategies in a hierarchical way.
        
        Break Point Priority (in order):
        1. Sentence endings (. ! ?) - best for readability
        2. Paragraph breaks (\n\n) - good for topic separation  
        3. Line breaks (\n) - reasonable fallback
        4. Spaces - prevents cutting words in half
        5. Character boundary - last resort
        
        Visual Example:
        Original: "Hello world! How are you?\n\nI am fine."
        Target size: 15 chars, Overlap: 3
        
        Chunk 1: "Hello world!" (found sentence ending at position 12)
        Chunk 2: "ld! How are you?" (overlaps 3 chars, found sentence ending)
        Chunk 3: "you?\n\nI am fine." (overlaps 3 chars, includes paragraph break)
        
        Args:
            text (str): The text we want to split into chunks
            chunk_size (int): Target size for each chunk (we try to get close to this)
            overlap (int): Number of characters to overlap between consecutive chunks
            
        Returns:
            List[str]: A list of text chunks with intelligent break points
            
        Example:
            chunker = SimpleChunker()
            chunks = chunker.recursive_character_chunking("Hello world! How are you?", 10, 2)
            # Result: ["Hello world!", "ld! How are", "are you?"]
        """
        # Input validation
        if not text or chunk_size <= 0:
            return []
        
        # Prevent overlap from being too large
        if overlap >= chunk_size:
            overlap = chunk_size - 1 if chunk_size > 1 else 0
        
        logger.info(f"Recursive chunking: {chunk_size} chars, {overlap} overlap")
        
        chunks = []  # List to store our resulting chunks
        start = 0    # Starting position in the text
        text_length = len(text)  # Total length of the input text
        
        # Main chunking loop
        while start < text_length:
            # Calculate the ideal end position
            end = min(start + chunk_size, text_length)
            
            # Try to find a good break point within the last 100 characters
            # This gives us flexibility to find natural boundaries
            if end < text_length:
                search_start = max(start, end - 100)
                
                # Priority 1: Look for sentence endings (. ! ?)
                # These are the best break points for readability
                for break_char in ['. ', '! ', '? ']:
                    break_point = text.rfind(break_char, search_start, end)
                    if break_point > start:  # Make sure we found something and it's not at the start
                        end = break_point + 1  # Include the punctuation
                        break
                else:
                    # Priority 2: Look for paragraph breaks (\n\n)
                    # These indicate topic changes
                    break_point = text.rfind('\n\n', search_start, end)
                    if break_point > start:
                        end = break_point
                    else:
                        # Priority 3: Look for line breaks (\n)
                        # These are reasonable fallbacks
                        break_point = text.rfind('\n', search_start, end)
                        if break_point > start:
                            end = break_point
                        else:
                            # Priority 4: Look for spaces
                            # This prevents cutting words in half
                            break_point = text.rfind(' ', search_start, end)
                            if break_point > start:
                                end = break_point
            
            # Extract the chunk and clean it
            chunk = text[start:end].strip()
            if chunk:  # Only add non-empty chunks
                chunks.append(chunk)
            
            # Move start position with overlap
            # This creates overlapping chunks for better context
            new_start = end - overlap
            
            # Safety check: ensure we always make progress
            # This prevents infinite loops if overlap is too large
            if new_start <= start:
                new_start = start + 1  # Force progress by at least 1 character
            
            start = new_start
            
            # Final safety check: if we've reached the end, stop
            if start >= text_length:
                break
        
        logger.info(f"Generated {len(chunks)} recursive chunks")
        return chunks

# This section only runs when the file is executed directly (not when imported)
if __name__ == "__main__":
    """
    Test section - demonstrates how to use the SimpleChunker class.
    
    This code runs when you execute the file directly with: python chunking_simple.py
    It shows students how to:
    1. Create an instance of the chunker
    2. Test all three chunking strategies
    3. Compare the results of different approaches
    4. See how different parameters affect the output
    """
    
    # Create a new instance of our chunker
    chunker = SimpleChunker()
    
    # Sample text for testing - this represents a typical document
    # It has multiple paragraphs with different topics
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
    
    # Test 1: Fixed length chunking
    # This will create chunks of exactly 100 characters with 20 character overlap
    fixed_chunks = chunker.fixed_length_chunking(sample_text, 100, 20)
    print(f"Fixed length: {len(fixed_chunks)} chunks")
    
    # Test 2: Semantic chunking
    # This will try to keep paragraphs and sentences together, max 200 characters
    semantic_chunks = chunker.semantic_chunking(sample_text, 200)
    print(f"Semantic: {len(semantic_chunks)} chunks")
    
    # Test 3: Recursive chunking
    # This will try to find good break points, target 150 characters with 20 overlap
    recursive_chunks = chunker.recursive_character_chunking(sample_text, 150, 20)
    print(f"Recursive: {len(recursive_chunks)} chunks")
    
    # Show sample chunks to see the differences
    print("\nSample chunks (first 2 from fixed-length method):")
    for i, chunk in enumerate(fixed_chunks[:2]):
        # Show first 50 characters of each chunk
        print(f"Fixed {i+1}: {chunk[:50]}...")
    
    print("\nTry running this file to see how different chunking strategies work!")
    print("You can modify the parameters (chunk_size, overlap, max_chunk_size) to see how they affect the results.")
