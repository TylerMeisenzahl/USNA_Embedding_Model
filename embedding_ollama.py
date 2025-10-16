"""
Ollama-based Embedding Generator for EmbeddingGemma:300m

This module uses Ollama to access EmbeddingGemma:300m for generating embeddings.
Much simpler and more reliable than direct Hugging Face integration.
"""
import requests
import json
import logging
import time
from typing import List, Dict, Any, Optional
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OllamaEmbeddingGenerator:
    """
    A simple embedding generator using Ollama to access EmbeddingGemma:300m.
    """
    
    def __init__(self, model_name: str = "embeddinggemma:300m", base_url: str = "http://localhost:11434"):
        """
        Initialize the Ollama embedding generator.
        
        Args:
            model_name (str): Name of the model in Ollama
            base_url (str): Base URL for Ollama API
        """
        self.model_name = model_name
        self.base_url = base_url
        self.embedding_url = f"{base_url}/api/embeddings"
        
        logger.info(f"Initialized OllamaEmbeddingGenerator with model: {model_name}")
        logger.info(f"Ollama API URL: {self.embedding_url}")
    
    def check_ollama_connection(self) -> bool:
        """
        Check if Ollama is running and accessible.
        
        Returns:
            bool: True if Ollama is accessible, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                logger.info("✅ Ollama is running and accessible")
                return True
            else:
                logger.error(f"❌ Ollama returned status code: {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            logger.error(f"❌ Cannot connect to Ollama: {str(e)}")
            logger.error("💡 Make sure Ollama is running: ollama serve")
            return False
    
    def check_model_availability(self) -> bool:
        """
        Check if the embedding model is available in Ollama.
        
        Returns:
            bool: True if model is available, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [model["name"] for model in models]
                
                if self.model_name in model_names:
                    logger.info(f"✅ Model {self.model_name} is available")
                    return True
                else:
                    logger.warning(f"⚠️  Model {self.model_name} not found in Ollama")
                    logger.info(f"Available models: {model_names}")
                    logger.info(f"💡 To install the model, run: ollama pull {self.model_name}")
                    return False
            else:
                logger.error(f"❌ Failed to get model list: {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            logger.error(f"❌ Error checking model availability: {str(e)}")
            return False
    
    def generate_embedding(self, text: str) -> Optional[List[float]]:
        """
        Generate embedding for a single text.
        
        Args:
            text (str): Text to embed
            
        Returns:
            Optional[List[float]]: Embedding vector or None if failed
        """
        try:
            payload = {
                "model": self.model_name,
                "prompt": text
            }
            
            response = requests.post(
                self.embedding_url,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                embedding = result.get("embedding")
                if embedding:
                    logger.debug(f"Generated embedding with {len(embedding)} dimensions")
                    return embedding
                else:
                    logger.error("❌ No embedding in response")
                    return None
            else:
                logger.error(f"❌ Embedding request failed: {response.status_code}")
                logger.error(f"Response: {response.text}")
                return None
                
        except requests.exceptions.RequestException as e:
            logger.error(f"❌ Error generating embedding: {str(e)}")
            return None
    
    def generate_embeddings(self, texts: List[str]) -> Optional[np.ndarray]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts (List[str]): List of texts to embed
            
        Returns:
            Optional[np.ndarray]: Array of embeddings or None if failed
        """
        if not texts:
            logger.warning("No texts provided for embedding generation")
            return None
        
        logger.info(f"Generating embeddings for {len(texts)} texts...")
        
        embeddings = []
        failed_count = 0
        
        for i, text in enumerate(texts):
            logger.info(f"Processing text {i+1}/{len(texts)}")
            
            embedding = self.generate_embedding(text)
            if embedding:
                embeddings.append(embedding)
            else:
                failed_count += 1
                logger.warning(f"Failed to generate embedding for text {i+1}")
        
        if failed_count > 0:
            logger.warning(f"Failed to generate {failed_count}/{len(texts)} embeddings")
        
        if embeddings:
            embeddings_array = np.array(embeddings)
            logger.info(f"✅ Successfully generated {len(embeddings)} embeddings")
            logger.info(f"📊 Embedding shape: {embeddings_array.shape}")
            return embeddings_array
        else:
            logger.error("❌ Failed to generate any embeddings")
            return None
    
    def setup_model(self) -> bool:
        """
        Check Ollama connection and model availability.
        
        Returns:
            bool: True if everything is ready, False otherwise
        """
        logger.info("🔍 Checking Ollama setup...")
        
        # Check Ollama connection
        if not self.check_ollama_connection():
            return False
        
        # Check model availability
        if not self.check_model_availability():
            return False
        
        logger.info("✅ Ollama setup is ready!")
        return True

if __name__ == "__main__":
    # Test the Ollama embedding generator
    generator = OllamaEmbeddingGenerator()
    
    print("Testing Ollama Embedding Generator...")
    print("=" * 50)
    
    # Check setup
    if generator.setup_model():
        # Test with sample texts
        sample_texts = [
            "Machine learning is a subset of artificial intelligence.",
            "Deep learning uses neural networks with multiple layers.",
            "Natural language processing helps computers understand human language."
        ]
        
        print(f"\n🔧 Generating embeddings for {len(sample_texts)} sample texts...")
        embeddings = generator.generate_embeddings(sample_texts)
        
        if embeddings is not None:
            print(f"✅ Success! Generated embeddings with shape: {embeddings.shape}")
            print(f"📊 Embedding statistics:")
            print(f"   - Mean: {embeddings.mean():.4f}")
            print(f"   - Std: {embeddings.std():.4f}")
            print(f"   - Min: {embeddings.min():.4f}")
            print(f"   - Max: {embeddings.max():.4f}")
        else:
            print("❌ Failed to generate embeddings")
    else:
        print("❌ Ollama setup failed")
        print("\n💡 Setup instructions:")
        print("1. Install Ollama: https://ollama.ai/")
        print("2. Start Ollama: ollama serve")
        print("3. Pull the model: ollama pull embeddinggemma:300m")
