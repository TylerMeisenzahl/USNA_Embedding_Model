"""
Simple Question Generator using Ollama

This module generates questions from text chunks using Gemma3:1b via Ollama.
Simplified version for easy testing.
"""
import requests
import json
import logging
import time
from typing import List, Dict, Any, Optional

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleQuestionGenerator:
    """
    A simple question generator using Ollama to access Gemma3:1b.
    """
    
    def __init__(self, model_name: str = "gemma3:1b", base_url: str = "http://localhost:11434"):
        """
        Initialize the question generator.
        
        Args:
            model_name (str): Name of the model in Ollama
            base_url (str): Base URL for Ollama API
        """
        self.model_name = model_name
        self.base_url = base_url
        self.generate_url = f"{base_url}/api/generate"
        
        logger.info(f"Initialized SimpleQuestionGenerator with model: {model_name}")
        logger.info(f"Ollama API URL: {self.generate_url}")
    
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
        Check if the question generation model is available in Ollama.
        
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
    
    def generate_questions_for_chunk(self, chunk: str, num_questions: int = 3) -> List[str]:
        """
        Generate questions for a single text chunk.
        
        Args:
            chunk (str): Text chunk to generate questions for
            num_questions (int): Number of questions to generate
            
        Returns:
            List[str]: List of generated questions
        """
        try:
            # Create a prompt for question generation
            prompt = f"""Based on the following text, generate {num_questions} relevant questions that someone might ask about this content. Make the questions specific, clear, and answerable from the text.

Text: {chunk}

Questions:"""

            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_tokens": 200
                }
            }
            
            response = requests.post(
                self.generate_url,
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get("response", "")
                
                # Parse the questions from the response
                questions = self._parse_questions(response_text, num_questions)
                
                logger.debug(f"Generated {len(questions)} questions")
                return questions
            else:
                logger.error(f"❌ Question generation request failed: {response.status_code}")
                logger.error(f"Response: {response.text}")
                return []
                
        except requests.exceptions.RequestException as e:
            logger.error(f"❌ Error generating questions: {str(e)}")
            return []
    
    def _parse_questions(self, response_text: str, expected_count: int) -> List[str]:
        """
        Parse questions from the model response.
        
        Args:
            response_text (str): Raw response from the model
            expected_count (int): Expected number of questions
            
        Returns:
            List[str]: List of parsed questions
        """
        questions = []
        
        # Split by common question patterns
        lines = response_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if line and ('?' in line):
                # Clean up the question
                question = line.strip()
                # Remove numbering if present
                if question[0].isdigit() and ('.' in question or ')' in question):
                    question = question.split('.', 1)[-1].strip()
                    question = question.split(')', 1)[-1].strip()
                
                if question and question.endswith('?'):
                    questions.append(question)
        
        # If we didn't get enough questions, try to split by other patterns
        if len(questions) < expected_count:
            # Try splitting by question marks
            parts = response_text.split('?')
            for part in parts[:-1]:  # Skip the last part (usually incomplete)
                part = part.strip()
                if part:
                    # Find the last complete sentence
                    sentences = part.split('.')
                    if sentences:
                        last_sentence = sentences[-1].strip()
                        if last_sentence and len(last_sentence) > 10:
                            questions.append(last_sentence + '?')
        
        # Limit to expected count and ensure uniqueness
        unique_questions = []
        seen = set()
        for q in questions:
            if q not in seen and len(unique_questions) < expected_count:
                unique_questions.append(q)
                seen.add(q)
        
        return unique_questions
    
    def generate_questions_for_chunks(self, chunks: List[str], num_questions_per_chunk: int = 3) -> List[Dict[str, Any]]:
        """
        Generate questions for multiple text chunks.
        
        Args:
            chunks (List[str]): List of text chunks
            num_questions_per_chunk (int): Number of questions per chunk
            
        Returns:
            List[Dict[str, Any]]: List of chunk-question pairs
        """
        if not chunks:
            logger.warning("No chunks provided for question generation")
            return []
        
        logger.info(f"Generating {num_questions_per_chunk} questions for {len(chunks)} chunks...")
        
        results = []
        failed_count = 0
        
        for i, chunk in enumerate(chunks):
            logger.info(f"Processing chunk {i+1}/{len(chunks)}")
            
            questions = self.generate_questions_for_chunk(chunk, num_questions_per_chunk)
            
            if questions:
                results.append({
                    "chunk_index": i,
                    "chunk_text": chunk,
                    "questions": questions,
                    "num_questions": len(questions)
                })
            else:
                failed_count += 1
                logger.warning(f"Failed to generate questions for chunk {i+1}")
        
        if failed_count > 0:
            logger.warning(f"Failed to generate questions for {failed_count}/{len(chunks)} chunks")
        
        logger.info(f"✅ Successfully generated questions for {len(results)} chunks")
        return results
    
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
    # Test the question generator
    generator = SimpleQuestionGenerator()
    
    print("Testing Simple Question Generator...")
    print("=" * 50)
    
    # Check setup
    if generator.setup_model():
        # Test with sample chunks
        sample_chunks = [
            "Machine learning is a subset of artificial intelligence that focuses on algorithms and statistical models. These algorithms enable computer systems to improve their performance on a specific task through experience.",
            "Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers. These networks can learn complex patterns in data and have achieved remarkable success in various domains."
        ]
        
        print(f"\n🔧 Generating questions for {len(sample_chunks)} sample chunks...")
        results = generator.generate_questions_for_chunks(sample_chunks, num_questions_per_chunk=2)
        
        if results:
            print(f"✅ Success! Generated questions for {len(results)} chunks")
            for i, result in enumerate(results):
                print(f"\nChunk {i+1}:")
                print(f"  Questions: {result['num_questions']}")
                for j, question in enumerate(result['questions']):
                    print(f"    {j+1}. {question}")
        else:
            print("❌ Failed to generate questions")
    else:
        print("❌ Ollama setup failed")
        print("\n💡 Setup instructions:")
        print("1. Install Ollama: https://ollama.ai/")
        print("2. Start Ollama: ollama serve")
        print("3. Pull the model: ollama pull gemma3:1b")
