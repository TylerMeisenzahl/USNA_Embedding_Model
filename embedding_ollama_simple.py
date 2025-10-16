"""
Simple Ollama-based Embedding Generator - Educational Version for Undergraduate Learning

This module demonstrates how to generate embeddings (vector representations) of text using
AI models. Embeddings are numerical vectors that capture the meaning of text in a way
that computers can understand and work with.

Key Concepts Covered:
1. Embeddings: What they are and why they're useful for AI
2. HTTP API Communication: How to talk to external services
3. JSON Data Handling: Working with structured data
4. Error Handling: Dealing with network and API failures
5. Ollama Integration: Using local AI models

What are Embeddings?
- Embeddings are lists of numbers (vectors) that represent text
- Similar texts have similar embeddings (close numbers)
- They allow computers to understand meaning, not just words
- Used for search, classification, and similarity tasks

Example:
Text: "The cat sat on the mat"
Embedding: [0.1, -0.3, 0.7, 0.2, ...] (hundreds of numbers)

Author: Educational Module for USNA Embedding Model Project
"""

# Import statements with educational comments
import requests  # Library for making HTTP requests to web APIs
                # We use this to communicate with the Ollama service

import json      # Built-in library for working with JSON data
                # JSON is a common format for exchanging data between programs

import logging   # Built-in library for recording program activity
                # Helps us see what's happening and debug problems

import time      # Built-in library for time-related operations
                # We might use this for delays or timing operations

from typing import List, Dict, Any, Optional  # Type hints for better code documentation
                                             # List[float] means a list of floating-point numbers
                                             # Optional[X] means the value could be X or None

# Configure logging - set up how we want to record program activity
logging.basicConfig(
    level=logging.INFO,  # Show INFO level messages and above
    format='%(asctime)s - %(levelname)s - %(message)s'  # Format: "2024-01-15 10:30:45 - INFO - Message"
)
logger = logging.getLogger(__name__)  # Create a logger for this module

class SimpleOllamaEmbeddingGenerator:
    """
    A simple embedding generator that uses Ollama to create text embeddings.
    
    This class demonstrates how to:
    1. Connect to external AI services via HTTP APIs
    2. Send requests and receive responses in JSON format
    3. Handle errors gracefully when things go wrong
    4. Process multiple texts efficiently
    5. Validate that services are working correctly
    
    What is Ollama?
    - Ollama is a tool that runs AI models locally on your computer
    - It provides a simple HTTP API for interacting with models
    - You can use it without needing to upload data to external services
    - It's great for learning and experimentation
    """
    
    def __init__(self, model_name: str = "snowflake-arctic-embed2:latest", base_url: str = "http://localhost:11434"):
        """
        Initialize the embedding generator with connection settings.
        
        This method sets up the basic configuration for connecting to Ollama.
        It stores the model name and API URL that we'll use for all requests.
        
        Args:
            model_name (str): The name of the embedding model to use
                             Default: "snowflake-arctic-embed2:latest" (a good general-purpose model)
            base_url (str): The URL where Ollama is running
                           Default: "http://localhost:11434" (Ollama's default port)
        
        Example:
            # Use default settings
            generator = SimpleOllamaEmbeddingGenerator()
            
            # Use a different model
            generator = SimpleOllamaEmbeddingGenerator("embeddinggemma:300m")
            
            # Connect to Ollama running on a different computer
            generator = SimpleOllamaEmbeddingGenerator(base_url="http://192.168.1.100:11434")
        """
        # Store the configuration in instance variables
        # These will be available to all methods in this class
        self.model_name = model_name  # Which AI model to use for embeddings
        self.base_url = base_url      # Where to find the Ollama service
        self.embedding_url = f"{base_url}/api/embeddings"  # Full URL for embedding requests
        
        # Log the initialization for debugging
        logger.info(f"Initialized SimpleOllamaEmbeddingGenerator with model: {model_name}")
        logger.info(f"Ollama API URL: {self.embedding_url}")
    
    def check_ollama_connection(self) -> bool:
        """
        Check if Ollama is running and accessible on our computer.
        
        This method tests the connection to Ollama by making a simple HTTP request.
        It's like knocking on a door to see if someone is home.
        
        How it works:
        1. Send a GET request to Ollama's /api/tags endpoint
        2. This endpoint lists available models (doesn't require a specific model)
        3. If we get a 200 status code, Ollama is working
        4. If we get an error, Ollama isn't running or accessible
        
        Returns:
            bool: True if Ollama is accessible, False otherwise
            
        Example:
            generator = SimpleOllamaEmbeddingGenerator()
            if generator.check_ollama_connection():
                print("Ollama is ready!")
            else:
                print("Ollama is not running")
        """
        try:
            # Make a simple HTTP GET request to check if Ollama is responding
            # /api/tags is a lightweight endpoint that just lists available models
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            
            # HTTP status code 200 means "OK" - the request was successful
            if response.status_code == 200:
                logger.info("✅ Ollama is running and accessible")
                return True
            else:
                # Other status codes (like 404, 500, etc.) mean something went wrong
                logger.error(f"❌ Ollama returned status code: {response.status_code}")
                return False
                
        except requests.exceptions.RequestException as e:
            # This catches network errors like "connection refused" or "timeout"
            # These usually mean Ollama isn't running or isn't accessible
            logger.error(f"❌ Cannot connect to Ollama: {str(e)}")
            logger.error("💡 Make sure Ollama is running: ollama serve")
            return False
    
    def check_model_availability(self) -> bool:
        """
        Check if the specific embedding model we want to use is available in Ollama.
        
        This method checks if the model we specified in __init__ is actually installed
        and ready to use. It's like checking if a specific tool is in your toolbox.
        
        How it works:
        1. Get the list of all available models from Ollama
        2. Parse the JSON response to extract model names
        3. Check if our desired model is in that list
        4. Provide helpful error messages if it's not found
        
        Returns:
            bool: True if the model is available, False otherwise
            
        Example:
            generator = SimpleOllamaEmbeddingGenerator("embeddinggemma:300m")
            if generator.check_model_availability():
                print("Model is ready to use!")
            else:
                print("Need to install the model first")
        """
        try:
            # Get the list of all available models from Ollama
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            
            if response.status_code == 200:
                # Parse the JSON response to get the list of models
                # response.json() converts the JSON text into Python data structures
                models = response.json().get("models", [])
                
                # Extract just the model names from the response
                # Each model in the list is a dictionary with a "name" key
                model_names = [model["name"] for model in models]
                
                # Check if our desired model is in the list
                if self.model_name in model_names:
                    logger.info(f"✅ Model {self.model_name} is available")
                    return True
                else:
                    # Model not found - provide helpful information
                    logger.warning(f"⚠️  Model {self.model_name} not found in Ollama")
                    logger.info(f"Available models: {model_names}")
                    logger.info(f"💡 To install the model, run: ollama pull {self.model_name}")
                    return False
            else:
                # HTTP request failed
                logger.error(f"❌ Failed to get model list: {response.status_code}")
                return False
                
        except requests.exceptions.RequestException as e:
            # Network error occurred
            logger.error(f"❌ Error checking model availability: {str(e)}")
            return False
    
    def generate_embedding(self, text: str) -> Optional[List[float]]:
        """
        Generate an embedding (vector representation) for a single piece of text.
        
        This is the core method that converts text into numbers that represent its meaning.
        The embedding is a list of floating-point numbers (like [0.1, -0.3, 0.7, ...])
        that captures the semantic meaning of the text.
        
        How it works:
        1. Send the text to Ollama's embedding API
        2. Ollama processes the text using an AI model
        3. The model returns a list of numbers representing the text's meaning
        4. We parse and return those numbers
        
        Args:
            text (str): The text we want to convert into an embedding
                       Can be a sentence, paragraph, or any text
            
        Returns:
            Optional[List[float]]: A list of numbers representing the text's meaning,
                                  or None if something went wrong
            
        Example:
            generator = SimpleOllamaEmbeddingGenerator()
            embedding = generator.generate_embedding("The cat sat on the mat")
            if embedding:
                print(f"Generated embedding with {len(embedding)} dimensions")
                print(f"First few numbers: {embedding[:5]}")
            else:
                print("Failed to generate embedding")
        """
        try:
            # Prepare the data to send to Ollama
            # This is the "payload" - the information we're sending in our request
            payload = {
                "model": self.model_name,  # Which AI model to use
                "prompt": text             # The text we want to embed
            }
            
            # Send a POST request to Ollama's embedding endpoint
            # POST is used when we're sending data (unlike GET which just retrieves)
            response = requests.post(
                self.embedding_url,  # Where to send the request
                json=payload,        # The data to send (automatically converted to JSON)
                timeout=30           # Wait up to 30 seconds for a response
            )
            
            # Check if the request was successful
            if response.status_code == 200:
                # Parse the JSON response from Ollama
                result = response.json()
                logger.debug(f"Full response: {result}")
                
                # Different models might return embeddings under different keys
                # Try to find the embedding data in the response
                embedding = result.get("embedding") or result.get("embeddings") or result.get("data")
                
                if embedding:
                    # Handle different response formats
                    # Some models return embeddings in nested structures
                    if isinstance(embedding, list) and len(embedding) > 0:
                        if isinstance(embedding[0], dict):
                            # Embedding is nested in a dictionary
                            embedding = embedding[0].get("embedding", embedding[0].get("data"))
                    
                    # Validate that we have a proper embedding (list of numbers)
                    if embedding and isinstance(embedding, list):
                        logger.debug(f"Generated embedding with {len(embedding)} dimensions")
                        return embedding
                    else:
                        logger.error(f"❌ Invalid embedding format: {type(embedding)}")
                        return None
                else:
                    # No embedding found in the response
                    logger.error("❌ No embedding in response")
                    logger.error(f"Available keys: {list(result.keys())}")
                    if 'embedding' in result:
                        logger.error(f"Embedding key exists but value is: {type(result['embedding'])} - {result['embedding']}")
                    return None
            else:
                # Request failed - log the error details
                logger.error(f"❌ Embedding request failed: {response.status_code}")
                logger.error(f"Response: {response.text}")
                return None
                
        except requests.exceptions.RequestException as e:
            # Network or connection error
            logger.error(f"❌ Error generating embedding: {str(e)}")
            return None
    
    def generate_embeddings(self, texts: List[str]) -> Optional[List[List[float]]]:
        """
        Generate embeddings for multiple texts efficiently.
        
        This method processes a list of texts and generates embeddings for each one.
        It's more efficient than calling generate_embedding() multiple times because
        it provides progress tracking and handles errors gracefully.
        
        Args:
            texts (List[str]): A list of texts to convert into embeddings
            
        Returns:
            Optional[List[List[float]]]: A list of embeddings (one per input text),
                                        or None if all requests failed
            
        Example:
            generator = SimpleOllamaEmbeddingGenerator()
            texts = ["Hello world", "How are you?", "Good morning"]
            embeddings = generator.generate_embeddings(texts)
            if embeddings:
                print(f"Generated {len(embeddings)} embeddings")
        """
        # Input validation
        if not texts:
            logger.warning("No texts provided for embedding generation")
            return None
        
        logger.info(f"Generating embeddings for {len(texts)} texts...")
        
        embeddings = []  # Store successful embeddings
        failed_count = 0  # Count failed attempts
        
        # Process each text one by one
        for i, text in enumerate(texts):
            logger.info(f"Processing text {i+1}/{len(texts)}")
            
            # Generate embedding for this text
            embedding = self.generate_embedding(text)
            if embedding:
                embeddings.append(embedding)
            else:
                failed_count += 1
                logger.warning(f"Failed to generate embedding for text {i+1}")
        
        # Report results
        if failed_count > 0:
            logger.warning(f"Failed to generate {failed_count}/{len(texts)} embeddings")
        
        if embeddings:
            logger.info(f"✅ Successfully generated {len(embeddings)} embeddings")
            logger.info(f"📊 Embedding dimensions: {len(embeddings[0])}")
            return embeddings
        else:
            logger.error("❌ Failed to generate any embeddings")
            return None
    
    def setup_model(self) -> bool:
        """
        Check if Ollama is ready to generate embeddings.
        
        This is a convenience method that runs both connection and model checks.
        It's useful to call this before trying to generate embeddings to make sure
        everything is working properly.
        
        Returns:
            bool: True if Ollama is running and the model is available, False otherwise
            
        Example:
            generator = SimpleOllamaEmbeddingGenerator()
            if generator.setup_model():
                print("Ready to generate embeddings!")
            else:
                print("Need to fix Ollama setup first")
        """
        logger.info("🔍 Checking Ollama setup...")
        
        # First, check if Ollama is running
        if not self.check_ollama_connection():
            return False
        
        # Then, check if our model is available
        if not self.check_model_availability():
            return False
        
        logger.info("✅ Ollama setup is ready!")
        return True

# This section only runs when the file is executed directly (not when imported)
if __name__ == "__main__":
    """
    Test section - demonstrates how to use the SimpleOllamaEmbeddingGenerator class.
    
    This code runs when you execute the file directly with: python embedding_ollama_simple.py
    It shows students how to:
    1. Create an instance of the generator
    2. Check if Ollama is set up correctly
    3. Generate embeddings for sample texts
    4. Analyze the results
    """
    
    # Create a new instance of our embedding generator
    generator = SimpleOllamaEmbeddingGenerator()
    
    print("Testing Simple Ollama Embedding Generator...")
    print("=" * 50)
    
    # Check if everything is set up correctly
    if generator.setup_model():
        # Test with sample texts that represent different topics
        sample_texts = [
            "Machine learning is a subset of artificial intelligence.",
            "Deep learning uses neural networks with multiple layers.",
            "Natural language processing helps computers understand human language."
        ]
        
        print(f"\n🔧 Generating embeddings for {len(sample_texts)} sample texts...")
        embeddings = generator.generate_embeddings(sample_texts)
        
        if embeddings is not None:
            print(f"✅ Success! Generated embeddings for {len(embeddings)} texts")
            print(f"📊 Embedding dimensions: {len(embeddings[0])}")
            
            # Calculate simple statistics about the embeddings
            # This helps us understand what the numbers look like
            all_values = [val for embedding in embeddings for val in embedding]
            mean_val = sum(all_values) / len(all_values)
            min_val = min(all_values)
            max_val = max(all_values)
            
            print(f"📊 Embedding statistics:")
            print(f"   - Mean: {mean_val:.4f}")
            print(f"   - Min: {min_val:.4f}")
            print(f"   - Max: {max_val:.4f}")
        else:
            print("❌ Failed to generate embeddings")
    else:
        print("❌ Ollama setup failed")
        print("\n💡 Setup instructions:")
        print("1. Install Ollama: https://ollama.ai/")
        print("2. Start Ollama: ollama serve")
        print("3. Pull the model: ollama pull embeddinggemma:300m")
