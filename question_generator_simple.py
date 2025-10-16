"""
Simple Question Generator - Educational Version for Undergraduate Learning

This module demonstrates how to use AI models to automatically generate questions from text.
It's a key component in creating training data for AI systems and educational content.

Key Concepts Covered:
1. Question Generation: Using AI to create questions from text content
2. Prompt Engineering: How to write effective prompts for AI models
3. Text Parsing: Extracting structured information from AI responses
4. Batch Processing: Handling multiple texts efficiently
5. Error Handling: Dealing with AI model failures gracefully

What is Question Generation?
- AI models can read text and create relevant questions about it
- This is useful for creating quizzes, training data, and educational content
- The AI understands the content and generates questions that test comprehension
- Questions can be factual, analytical, or conceptual

Example:
Input Text: "Machine learning is a subset of AI that focuses on algorithms."
Generated Questions:
1. "What is machine learning a subset of?"
2. "What does machine learning focus on?"
3. "How does machine learning relate to artificial intelligence?"

Author: Educational Module for USNA Embedding Model Project
"""

# Import statements with educational comments
import requests  # For making HTTP requests to the Ollama API
import json      # For working with JSON data from the API
import logging   # For recording what the program is doing
import time      # For timing operations (if needed)

from typing import List, Dict, Any, Optional  # Type hints for better code documentation

# Configure logging - set up how we want to record program activity
logging.basicConfig(
    level=logging.INFO,  # Show INFO level messages and above
    format='%(asctime)s - %(levelname)s - %(message)s'  # Format: "2024-01-15 10:30:45 - INFO - Message"
)
logger = logging.getLogger(__name__)  # Create a logger for this module

class SimpleQuestionGenerator:
    """
    A simple question generator that uses AI models to create questions from text.
    
    This class demonstrates how to:
    1. Use AI models for text generation tasks
    2. Write effective prompts to get good results
    3. Parse and clean AI-generated text
    4. Handle multiple texts efficiently
    5. Deal with errors and edge cases
    
    The generator uses a language model (like Gemma3:1b) to understand text content
    and automatically generate relevant questions that test comprehension.
    """
    
    def __init__(self, model_name: str = "gemma3:1b", base_url: str = "http://localhost:11434"):
        """
        Initialize the question generator with connection settings.
        
        Args:
            model_name (str): The name of the AI model to use for question generation
                             Default: "gemma3:1b" (a good general-purpose language model)
            base_url (str): The URL where Ollama is running
                           Default: "http://localhost:11434" (Ollama's default port)
        
        Example:
            # Use default settings
            generator = SimpleQuestionGenerator()
            
            # Use a different model
            generator = SimpleQuestionGenerator("llama3:8b")
        """
        # Store configuration for connecting to Ollama
        self.model_name = model_name  # Which AI model to use
        self.base_url = base_url      # Where to find Ollama
        self.generate_url = f"{base_url}/api/generate"  # Full URL for text generation
        
        # Log the initialization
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
        Generate questions for a single piece of text using AI.
        
        This is the core method that converts text into relevant questions.
        It demonstrates prompt engineering - the art of writing instructions
        that get good results from AI models.
        
        How it works:
        1. Create a prompt that tells the AI what to do
        2. Send the prompt to the AI model via Ollama
        3. Parse the AI's response to extract questions
        4. Clean and validate the questions
        
        Args:
            chunk (str): The text we want to generate questions about
            num_questions (int): How many questions to generate (default: 3)
            
        Returns:
            List[str]: A list of questions about the text, or empty list if failed
            
        Example:
            generator = SimpleQuestionGenerator()
            questions = generator.generate_questions_for_chunk(
                "Python is a programming language.", 
                num_questions=2
            )
            # Result: ["What is Python?", "What type of language is Python?"]
        """
        try:
            # Create a prompt - this is the instruction we give to the AI
            # Good prompts are clear, specific, and include examples
            prompt = f"""Based on the following text, generate {num_questions} relevant questions that someone might ask about this content. Make the questions specific, clear, and answerable from the text.

Text: {chunk}

Questions:"""

            # Prepare the request data for Ollama
            payload = {
                "model": self.model_name,  # Which AI model to use
                "prompt": prompt,          # The instruction we're sending
                "stream": False,           # Get the complete response at once
                "options": {
                    "temperature": 0.7,    # Controls randomness (0.0 = deterministic, 1.0 = very random)
                    "top_p": 0.9,         # Controls diversity of responses
                    "max_tokens": 200      # Maximum length of response
                }
            }
            
            # Send the request to Ollama
            response = requests.post(
                self.generate_url,  # Where to send the request
                json=payload,       # The data to send
                timeout=60          # Wait up to 60 seconds for response
            )
            
            # Check if the request was successful
            if response.status_code == 200:
                # Parse the JSON response from Ollama
                result = response.json()
                response_text = result.get("response", "")
                
                # Extract questions from the AI's response
                questions = self._parse_questions(response_text, num_questions)
                
                logger.debug(f"Generated {len(questions)} questions")
                return questions
            else:
                # Request failed
                logger.error(f"❌ Question generation request failed: {response.status_code}")
                logger.error(f"Response: {response.text}")
                return []
                
        except requests.exceptions.RequestException as e:
            # Network or connection error
            logger.error(f"❌ Error generating questions: {str(e)}")
            return []
    
    def _parse_questions(self, response_text: str, expected_count: int) -> List[str]:
        """
        Parse and clean questions from the AI model's response.
        
        AI models don't always return perfectly formatted questions, so we need
        to extract and clean them. This method demonstrates text processing
        techniques for handling AI-generated content.
        
        How it works:
        1. Split the response into lines
        2. Look for lines containing question marks
        3. Clean up numbering and formatting
        4. Try alternative parsing if we don't get enough questions
        5. Remove duplicates and limit to expected count
        
        Args:
            response_text (str): The raw text response from the AI model
            expected_count (int): How many questions we were trying to generate
            
        Returns:
            List[str]: A list of clean, properly formatted questions
        """
        questions = []
        
        # Method 1: Split by lines and look for question marks
        lines = response_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if line and ('?' in line):
                # Clean up the question
                question = line.strip()
                
                # Remove numbering if present (e.g., "1. What is...?" or "1) What is...?")
                if question[0].isdigit() and ('.' in question or ')' in question):
                    question = question.split('.', 1)[-1].strip()
                    question = question.split(')', 1)[-1].strip()
                
                # Only keep questions that end with a question mark
                if question and question.endswith('?'):
                    questions.append(question)
        
        # Method 2: If we didn't get enough questions, try splitting by question marks
        if len(questions) < expected_count:
            parts = response_text.split('?')
            for part in parts[:-1]:  # Skip the last part (usually incomplete)
                part = part.strip()
                if part:
                    # Find the last complete sentence in this part
                    sentences = part.split('.')
                    if sentences:
                        last_sentence = sentences[-1].strip()
                        # Only add if it's long enough to be a real question
                        if last_sentence and len(last_sentence) > 10:
                            questions.append(last_sentence + '?')
        
        # Method 3: Remove duplicates and limit to expected count
        unique_questions = []
        seen = set()  # Use a set to track questions we've already seen
        for q in questions:
            if q not in seen and len(unique_questions) < expected_count:
                unique_questions.append(q)
                seen.add(q)
        
        return unique_questions
    
    def generate_questions_for_chunks(self, chunks: List[str], num_questions_per_chunk: int = 3) -> List[Dict[str, Any]]:
        """
        Generate questions for multiple text chunks efficiently.
        
        This method processes a list of text chunks and generates questions for each one.
        It's useful for batch processing and provides detailed results for each chunk.
        
        Args:
            chunks (List[str]): A list of text chunks to generate questions for
            num_questions_per_chunk (int): How many questions to generate per chunk (default: 3)
            
        Returns:
            List[Dict[str, Any]]: A list of dictionaries, each containing:
                - "chunk_index": The position of this chunk in the input list
                - "chunk_text": The original text of the chunk
                - "questions": List of generated questions
                - "num_questions": Number of questions generated
            
        Example:
            generator = SimpleQuestionGenerator()
            chunks = ["Text about AI", "Text about programming"]
            results = generator.generate_questions_for_chunks(chunks, num_questions_per_chunk=2)
            for result in results:
                print(f"Chunk {result['chunk_index']}: {result['num_questions']} questions")
        """
        # Input validation
        if not chunks:
            logger.warning("No chunks provided for question generation")
            return []
        
        logger.info(f"Generating {num_questions_per_chunk} questions for {len(chunks)} chunks...")
        
        results = []  # Store successful results
        failed_count = 0  # Count failed attempts
        
        # Process each chunk
        for i, chunk in enumerate(chunks):
            logger.info(f"Processing chunk {i+1}/{len(chunks)}")
            
            # Generate questions for this chunk
            questions = self.generate_questions_for_chunk(chunk, num_questions_per_chunk)
            
            if questions:
                # Store the results with metadata
                results.append({
                    "chunk_index": i,           # Which chunk this is
                    "chunk_text": chunk,        # The original text
                    "questions": questions,     # The generated questions
                    "num_questions": len(questions)  # How many questions we got
                })
            else:
                failed_count += 1
                logger.warning(f"Failed to generate questions for chunk {i+1}")
        
        # Report results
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

# This section only runs when the file is executed directly (not when imported)
if __name__ == "__main__":
    """
    Test section - demonstrates how to use the SimpleQuestionGenerator class.
    
    This code runs when you execute the file directly with: python question_generator_simple.py
    It shows students how to:
    1. Create an instance of the generator
    2. Check if Ollama is set up correctly
    3. Generate questions for sample texts
    4. Display the results
    """
    
    # Create a new instance of our question generator
    generator = SimpleQuestionGenerator()
    
    print("Testing Simple Question Generator...")
    print("=" * 50)
    
    # Check if everything is set up correctly
    if generator.setup_model():
        # Test with sample text chunks about AI topics
        sample_chunks = [
            "Machine learning is a subset of artificial intelligence that focuses on algorithms and statistical models. These algorithms enable computer systems to improve their performance on a specific task through experience.",
            "Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers. These networks can learn complex patterns in data and have achieved remarkable success in various domains."
        ]
        
        print(f"\n🔧 Generating questions for {len(sample_chunks)} sample chunks...")
        results = generator.generate_questions_for_chunks(sample_chunks, num_questions_per_chunk=2)
        
        if results:
            print(f"✅ Success! Generated questions for {len(results)} chunks")
            # Display the results in a nice format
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
