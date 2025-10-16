"""
Question Generator Module for EmbeddingGemma Pipeline

This module handles the generation of questions from text chunks using the
Gemma3:1b model via Ollama. It creates diverse, relevant questions that can
be used for fine-tuning and evaluation purposes.

Key Features:
- Gemma3:1b model integration via Ollama
- Configurable question generation parameters
- Batch processing for efficiency
- Question quality validation
- Progress tracking and error handling
- Multiple question types and styles

Author: AI Assistant
Date: 2024
"""

import os
import json
import logging
import time
import asyncio
import aiohttp
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple
from dataclasses import dataclass, asdict
import re

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from config import (
    QUESTION_MODEL_NAME,
    OLLAMA_BASE_URL,
    QUESTION_GENERATION,
    PROCESSED_DATA_DIR,
    VALIDATION_CONFIG,
    ERROR_HANDLING
)

# Set up logging
logger = logging.getLogger(__name__)

# Set up rich console for better output formatting
console = Console()


@dataclass
class QuestionResult:
    """
    Result of question generation containing questions and metadata.
    
    Attributes:
        questions (List[str]): List of generated questions
        source_chunk (str): Original text chunk
        chunk_id (str): Identifier for the source chunk
        metadata (Dict[str, Any]): Additional metadata
        model_name (str): Name of the model used
        generation_time (float): Time taken for generation in seconds
        success (bool): Whether generation was successful
        error_message (Optional[str]): Error message if generation failed
    """
    questions: List[str]
    source_chunk: str
    chunk_id: str
    metadata: Dict[str, Any]
    model_name: str
    generation_time: float
    success: bool
    error_message: Optional[str] = None


@dataclass
class BatchQuestionResult:
    """
    Result of batch question generation.
    
    Attributes:
        results (List[QuestionResult]): List of individual question results
        total_questions (int): Total number of questions generated
        successful_generations (int): Number of successful generations
        failed_generations (int): Number of failed generations
        total_time (float): Total time taken for batch processing
        average_time_per_chunk (float): Average time per chunk
    """
    results: List[QuestionResult]
    total_questions: int
    successful_generations: int
    failed_generations: int
    total_time: float
    average_time_per_chunk: float


class QuestionGenerator:
    """
    A comprehensive question generator that uses Gemma3:1b via Ollama to create
    relevant questions from text chunks.
    
    This class provides methods to:
    1. Connect to Ollama API
    2. Generate questions from text chunks
    3. Validate and filter generated questions
    4. Process multiple chunks in batches
    5. Handle errors and retries
    6. Save and load question results
    """
    
    def __init__(
        self,
        model_name: str = None,
        base_url: str = None,
        questions_per_chunk: int = None,
        max_question_length: int = None,
        temperature: float = None,
        max_tokens: int = None,
        prompt_template: str = None
    ):
        """
        Initialize the question generator.
        
        Args:
            model_name (str, optional): Name of the Ollama model.
                Defaults to value from config.
            base_url (str, optional): Base URL for Ollama API.
                Defaults to value from config.
            questions_per_chunk (int, optional): Number of questions per chunk.
                Defaults to value from config.
            max_question_length (int, optional): Maximum question length.
                Defaults to value from config.
            temperature (float, optional): Sampling temperature.
                Defaults to value from config.
            max_tokens (int, optional): Maximum tokens for generation.
                Defaults to value from config.
            prompt_template (str, optional): Prompt template for generation.
                Defaults to value from config.
        """
        self.model_name = model_name or QUESTION_MODEL_NAME
        self.base_url = base_url or OLLAMA_BASE_URL
        self.questions_per_chunk = questions_per_chunk or QUESTION_GENERATION["questions_per_chunk"]
        self.max_question_length = max_question_length or QUESTION_GENERATION["max_question_length"]
        self.temperature = temperature or QUESTION_GENERATION["temperature"]
        self.max_tokens = max_tokens or QUESTION_GENERATION["max_tokens"]
        self.prompt_template = prompt_template or QUESTION_GENERATION["prompt_template"]
        
        # API endpoints
        self.generate_url = f"{self.base_url}/api/generate"
        self.models_url = f"{self.base_url}/api/tags"
        
        # Processing statistics
        self.total_chunks_processed = 0
        self.total_questions_generated = 0
        self.total_processing_time = 0.0
        self.total_errors = 0
        
        logger.info(f"Initialized QuestionGenerator with model: {self.model_name}")
        logger.info(f"Ollama URL: {self.base_url}")
    
    async def check_ollama_connection(self) -> bool:
        """
        Check if Ollama is running and accessible.
        
        Returns:
            bool: True if Ollama is accessible, False otherwise
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.base_url}/api/tags", timeout=5) as response:
                    if response.status == 200:
                        logger.info("Ollama connection successful")
                        return True
                    else:
                        logger.warning(f"Ollama returned status code: {response.status}")
                        return False
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {str(e)}")
            return False
    
    async def check_model_availability(self) -> bool:
        """
        Check if the specified model is available in Ollama.
        
        Returns:
            bool: True if model is available, False otherwise
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(self.models_url, timeout=10) as response:
                    if response.status == 200:
                        data = await response.json()
                        available_models = [model['name'] for model in data.get('models', [])]
                        
                        if self.model_name in available_models:
                            logger.info(f"Model {self.model_name} is available")
                            return True
                        else:
                            logger.warning(f"Model {self.model_name} not found. Available models: {available_models}")
                            return False
                    else:
                        logger.error(f"Failed to get model list: {response.status}")
                        return False
        except Exception as e:
            logger.error(f"Error checking model availability: {str(e)}")
            return False
    
    def _validate_chunk(self, chunk: str) -> None:
        """
        Validate a text chunk for question generation.
        
        Args:
            chunk (str): Text chunk to validate
            
        Raises:
            ValueError: If chunk is invalid
        """
        if not isinstance(chunk, str):
            raise ValueError("Chunk must be a string")
        
        if not chunk.strip():
            raise ValueError("Chunk cannot be empty or only whitespace")
        
        if len(chunk) < VALIDATION_CONFIG["min_chunk_length"]:
            raise ValueError(f"Chunk too short: {len(chunk)} characters")
        
        if len(chunk) > VALIDATION_CONFIG["max_chunk_length"]:
            raise ValueError(f"Chunk too long: {len(chunk)} characters")
    
    def _prepare_prompt(self, chunk: str) -> str:
        """
        Prepare the prompt for question generation.
        
        Args:
            chunk (str): Text chunk to generate questions for
            
        Returns:
            str: Formatted prompt
        """
        # Truncate chunk if too long to fit in prompt
        max_chunk_length = 2000  # Leave room for prompt template
        if len(chunk) > max_chunk_length:
            chunk = chunk[:max_chunk_length] + "..."
        
        # Format the prompt template
        prompt = self.prompt_template.format(chunk=chunk)
        
        return prompt
    
    def _parse_questions(self, response_text: str) -> List[str]:
        """
        Parse questions from the model response.
        
        Args:
            response_text (str): Raw response from the model
            
        Returns:
            List[str]: List of parsed questions
        """
        questions = []
        
        # Try to extract questions from the response
        # Look for numbered questions (1., 2., 3., etc.)
        question_patterns = [
            r'(\d+\.\s*[^?\n]*\?)',  # Numbered questions
            r'([A-Z][^?\n]*\?)',     # Questions starting with capital letter
            r'(\?\s*[^?\n]*\?)',     # Questions with question marks
        ]
        
        for pattern in question_patterns:
            matches = re.findall(pattern, response_text, re.MULTILINE | re.IGNORECASE)
            questions.extend(matches)
        
        # If no questions found with patterns, try to split by lines and filter
        if not questions:
            lines = response_text.split('\n')
            for line in lines:
                line = line.strip()
                if line and ('?' in line or line.endswith('?')):
                    # Clean up the question
                    question = re.sub(r'^\d+\.\s*', '', line)  # Remove numbering
                    question = question.strip()
                    if len(question) > 10 and len(question) < self.max_question_length:
                        questions.append(question)
        
        # Clean and validate questions
        cleaned_questions = []
        for question in questions:
            # Remove extra whitespace and clean up
            question = re.sub(r'\s+', ' ', question).strip()
            
            # Ensure it ends with a question mark
            if not question.endswith('?'):
                question += '?'
            
            # Validate question length and content
            if (10 <= len(question) <= self.max_question_length and 
                question.count('?') == 1 and  # Only one question mark
                len(question.split()) >= 3):  # At least 3 words
                cleaned_questions.append(question)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_questions = []
        for question in cleaned_questions:
            if question.lower() not in seen:
                seen.add(question.lower())
                unique_questions.append(question)
        
        # Limit to requested number of questions
        return unique_questions[:self.questions_per_chunk]
    
    async def generate_questions_for_chunk(
        self,
        chunk: str,
        chunk_id: str = None,
        retry_attempts: int = None
    ) -> QuestionResult:
        """
        Generate questions for a single text chunk.
        
        Args:
            chunk (str): Text chunk to generate questions for
            chunk_id (str, optional): Identifier for the chunk
            retry_attempts (int, optional): Number of retry attempts
            
        Returns:
            QuestionResult: Result containing generated questions
        """
        retry_attempts = retry_attempts or ERROR_HANDLING["retry_attempts"]
        chunk_id = chunk_id or f"chunk_{int(time.time())}"
        
        start_time = time.time()
        
        try:
            # Validate input
            self._validate_chunk(chunk)
            
            # Prepare prompt
            prompt = self._prepare_prompt(chunk)
            
            # Generate questions with retries
            questions = []
            last_error = None
            
            for attempt in range(retry_attempts):
                try:
                    questions = await self._call_ollama_api(prompt)
                    if questions:
                        break
                except Exception as e:
                    last_error = e
                    logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                    if attempt < retry_attempts - 1:
                        await asyncio.sleep(ERROR_HANDLING["retry_delay"])
            
            generation_time = time.time() - start_time
            
            if questions:
                # Update statistics
                self.total_chunks_processed += 1
                self.total_questions_generated += len(questions)
                self.total_processing_time += generation_time
                
                logger.info(f"Generated {len(questions)} questions for chunk {chunk_id}")
                
                return QuestionResult(
                    questions=questions,
                    source_chunk=chunk,
                    chunk_id=chunk_id,
                    metadata={
                        "prompt_length": len(prompt),
                        "chunk_length": len(chunk),
                        "attempts": retry_attempts,
                        "timestamp": time.time()
                    },
                    model_name=self.model_name,
                    generation_time=generation_time,
                    success=True
                )
            else:
                # Update error statistics
                self.total_errors += 1
                
                return QuestionResult(
                    questions=[],
                    source_chunk=chunk,
                    chunk_id=chunk_id,
                    metadata={
                        "error": str(last_error) if last_error else "No questions generated",
                        "attempts": retry_attempts,
                        "timestamp": time.time()
                    },
                    model_name=self.model_name,
                    generation_time=generation_time,
                    success=False,
                    error_message=str(last_error) if last_error else "No questions generated"
                )
        
        except Exception as e:
            generation_time = time.time() - start_time
            self.total_errors += 1
            
            logger.error(f"Error generating questions for chunk {chunk_id}: {str(e)}")
            
            return QuestionResult(
                questions=[],
                source_chunk=chunk,
                chunk_id=chunk_id,
                metadata={
                    "error": str(e),
                    "timestamp": time.time()
                },
                model_name=self.model_name,
                generation_time=generation_time,
                success=False,
                error_message=str(e)
            )
    
    async def _call_ollama_api(self, prompt: str) -> List[str]:
        """
        Call the Ollama API to generate questions.
        
        Args:
            prompt (str): Prompt to send to the model
            
        Returns:
            List[str]: Generated questions
            
        Raises:
            Exception: If API call fails
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "stop": ["\n\n", "---", "###"]
            }
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                self.generate_url,
                json=payload,
                timeout=30
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    response_text = data.get("response", "")
                    
                    if response_text:
                        questions = self._parse_questions(response_text)
                        return questions
                    else:
                        raise Exception("Empty response from Ollama")
                else:
                    error_text = await response.text()
                    raise Exception(f"Ollama API error {response.status}: {error_text}")
    
    async def generate_questions_batch(
        self,
        chunks: List[str],
        chunk_ids: Optional[List[str]] = None,
        show_progress: bool = True
    ) -> BatchQuestionResult:
        """
        Generate questions for multiple chunks in parallel.
        
        Args:
            chunks (List[str]): List of text chunks
            chunk_ids (Optional[List[str]]): List of chunk identifiers
            show_progress (bool): Whether to show progress bar
            
        Returns:
            BatchQuestionResult: Batch result containing all individual results
        """
        if not chunks:
            raise ValueError("Chunks list cannot be empty")
        
        if chunk_ids and len(chunk_ids) != len(chunks):
            raise ValueError("Chunk IDs length must match chunks length")
        
        # Generate chunk IDs if not provided
        if not chunk_ids:
            chunk_ids = [f"chunk_{i:04d}" for i in range(len(chunks))]
        
        logger.info(f"Generating questions for {len(chunks)} chunks")
        start_time = time.time()
        
        # Create tasks for parallel processing
        tasks = []
        for i, chunk in enumerate(chunks):
            task = self.generate_questions_for_chunk(chunk, chunk_ids[i])
            tasks.append(task)
        
        # Execute tasks with progress tracking
        if show_progress:
            progress = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=console
            )
            
            with progress:
                task = progress.add_task("Generating questions...", total=len(tasks))
                
                results = []
                for coro in asyncio.as_completed(tasks):
                    result = await coro
                    results.append(result)
                    progress.update(task, advance=1)
        else:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Handle any exceptions
            processed_results = []
            for result in results:
                if isinstance(result, Exception):
                    # Create error result
                    error_result = QuestionResult(
                        questions=[],
                        source_chunk="",
                        chunk_id="error",
                        metadata={"error": str(result)},
                        model_name=self.model_name,
                        generation_time=0.0,
                        success=False,
                        error_message=str(result)
                    )
                    processed_results.append(error_result)
                else:
                    processed_results.append(result)
            
            results = processed_results
        
        total_time = time.time() - start_time
        
        # Calculate statistics
        total_questions = sum(len(result.questions) for result in results)
        successful_generations = sum(1 for result in results if result.success)
        failed_generations = len(results) - successful_generations
        average_time_per_chunk = total_time / len(chunks) if chunks else 0
        
        logger.info(f"Batch generation completed: {total_questions} questions in {total_time:.2f}s")
        
        return BatchQuestionResult(
            results=results,
            total_questions=total_questions,
            successful_generations=successful_generations,
            failed_generations=failed_generations,
            total_time=total_time,
            average_time_per_chunk=average_time_per_chunk
        )
    
    def save_question_results(
        self,
        results: Union[QuestionResult, BatchQuestionResult],
        output_path: Union[str, Path]
    ) -> None:
        """
        Save question generation results to file.
        
        Args:
            results (Union[QuestionResult, BatchQuestionResult]): Results to save
            output_path (Union[str, Path]): Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert results to serializable format
        if isinstance(results, QuestionResult):
            data = asdict(results)
        else:  # BatchQuestionResult
            data = {
                "results": [asdict(result) for result in results.results],
                "total_questions": results.total_questions,
                "successful_generations": results.successful_generations,
                "failed_generations": results.failed_generations,
                "total_time": results.total_time,
                "average_time_per_chunk": results.average_time_per_chunk
            }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved question results to: {output_path}")
    
    def load_question_results(self, input_path: Union[str, Path]) -> Union[QuestionResult, BatchQuestionResult]:
        """
        Load question generation results from file.
        
        Args:
            input_path (Union[str, Path]): Input file path
            
        Returns:
            Union[QuestionResult, BatchQuestionResult]: Loaded results
        """
        input_path = Path(input_path)
        
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Determine if it's a single result or batch result
        if "results" in data and "total_questions" in data:
            # Batch result
            results = [QuestionResult(**result_data) for result_data in data["results"]]
            return BatchQuestionResult(
                results=results,
                total_questions=data["total_questions"],
                successful_generations=data["successful_generations"],
                failed_generations=data["failed_generations"],
                total_time=data["total_time"],
                average_time_per_chunk=data["average_time_per_chunk"]
            )
        else:
            # Single result
            return QuestionResult(**data)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get processing statistics.
        
        Returns:
            Dict[str, Any]: Processing statistics
        """
        return {
            "total_chunks_processed": self.total_chunks_processed,
            "total_questions_generated": self.total_questions_generated,
            "total_processing_time": self.total_processing_time,
            "total_errors": self.total_errors,
            "average_questions_per_chunk": (
                self.total_questions_generated / max(self.total_chunks_processed, 1)
            ),
            "average_time_per_chunk": (
                self.total_processing_time / max(self.total_chunks_processed, 1)
            ),
            "success_rate": (
                (self.total_chunks_processed - self.total_errors) / max(self.total_chunks_processed, 1)
            ),
            "model_name": self.model_name,
            "base_url": self.base_url
        }


async def main():
    """
    Main function to demonstrate question generation capabilities.
    This function can be used for testing and as an example of how to use the QuestionGenerator class.
    """
    console.print("❓ Question Generator Module - Demonstration", style="bold blue")
    
    # Initialize question generator
    generator = QuestionGenerator()
    
    try:
        # Check Ollama connection
        console.print("🔍 Checking Ollama connection...", style="blue")
        if not await generator.check_ollama_connection():
            console.print("❌ Cannot connect to Ollama. Please ensure Ollama is running.", style="red")
            return
        
        # Check model availability
        console.print(f"🔍 Checking model availability: {generator.model_name}", style="blue")
        if not await generator.check_model_availability():
            console.print(f"❌ Model {generator.model_name} not available. Please pull the model first.", style="red")
            return
        
        console.print("✅ Ollama connection and model availability confirmed!", style="green")
        
        # Sample text chunks for demonstration
        sample_chunks = [
            "Machine learning is a subset of artificial intelligence that focuses on algorithms and statistical models. These algorithms enable computer systems to improve their performance on a specific task through experience.",
            "Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers. These networks can learn complex patterns in data and have achieved remarkable success in various domains.",
            "Natural language processing combines computational linguistics with machine learning to help computers understand human language. It involves tasks like text classification, sentiment analysis, and language translation."
        ]
        
        # Generate questions for all chunks
        console.print(f"\n📝 Generating questions for {len(sample_chunks)} sample chunks...")
        batch_result = await generator.generate_questions_batch(sample_chunks)
        
        # Display results
        console.print(f"\n✅ Question generation completed!")
        console.print(f"📊 Batch Results:")
        console.print(f"  - Total questions: {batch_result.total_questions}")
        console.print(f"  - Successful generations: {batch_result.successful_generations}")
        console.print(f"  - Failed generations: {batch_result.failed_generations}")
        console.print(f"  - Total time: {batch_result.total_time:.2f}s")
        console.print(f"  - Average time per chunk: {batch_result.average_time_per_chunk:.2f}s")
        
        # Show individual results
        console.print(f"\n📋 Individual Results:")
        for i, result in enumerate(batch_result.results):
            if result.success:
                console.print(f"\n  Chunk {i+1} ({result.chunk_id}):")
                console.print(f"    Questions generated: {len(result.questions)}")
                console.print(f"    Generation time: {result.generation_time:.2f}s")
                for j, question in enumerate(result.questions, 1):
                    console.print(f"    {j}. {question}")
            else:
                console.print(f"\n  Chunk {i+1} ({result.chunk_id}): ❌ Failed")
                console.print(f"    Error: {result.error_message}")
        
        # Save results
        output_dir = PROCESSED_DATA_DIR / "questions_demo"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        generator.save_question_results(batch_result, output_dir / "questions.json")
        console.print(f"\n💾 Question results saved to: {output_dir}")
        
        # Show statistics
        stats = generator.get_statistics()
        console.print(f"\n📈 Processing Statistics:")
        for key, value in stats.items():
            if isinstance(value, float):
                console.print(f"  - {key}: {value:.3f}")
            else:
                console.print(f"  - {key}: {value}")
        
    except Exception as e:
        console.print(f"❌ Error: {str(e)}", style="red")
        logger.error(f"Error in main function: {str(e)}")


if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main())
