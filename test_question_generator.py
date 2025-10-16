"""
Unit Tests for Question Generator Module

This module contains comprehensive unit tests for the QuestionGenerator class
and related functionality including Ollama API integration, question parsing,
batch processing, and error handling.

Test Categories:
1. QuestionGenerator initialization and configuration
2. Ollama API connection and model availability
3. Input validation and preprocessing
4. Question generation functionality
5. Question parsing and validation
6. Batch processing and parallel execution
7. File I/O operations (save/load)
8. Error handling and retry logic
9. Integration tests

Author: AI Assistant
Date: 2024
"""

import unittest
import tempfile
import json
import asyncio
from pathlib import Path
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from typing import List, Dict, Any

import pytest
import aiohttp

# Import the modules under test
from question_generator import QuestionGenerator, QuestionResult, BatchQuestionResult


class TestQuestionResult(unittest.TestCase):
    """Test cases for QuestionResult data structure."""
    
    def test_question_result_creation(self):
        """Test creating QuestionResult with all fields."""
        questions = ["What is machine learning?", "How does it work?"]
        metadata = {"chunk_length": 100, "timestamp": 1234567890}
        
        result = QuestionResult(
            questions=questions,
            source_chunk="Machine learning is a subset of AI.",
            chunk_id="chunk_001",
            metadata=metadata,
            model_name="gemma3:1b",
            generation_time=1.5,
            success=True
        )
        
        self.assertEqual(result.questions, questions)
        self.assertEqual(result.source_chunk, "Machine learning is a subset of AI.")
        self.assertEqual(result.chunk_id, "chunk_001")
        self.assertEqual(result.metadata, metadata)
        self.assertEqual(result.model_name, "gemma3:1b")
        self.assertEqual(result.generation_time, 1.5)
        self.assertTrue(result.success)
        self.assertIsNone(result.error_message)
    
    def test_question_result_with_error(self):
        """Test creating QuestionResult with error."""
        result = QuestionResult(
            questions=[],
            source_chunk="Test chunk",
            chunk_id="chunk_002",
            metadata={},
            model_name="gemma3:1b",
            generation_time=0.5,
            success=False,
            error_message="API error"
        )
        
        self.assertEqual(result.questions, [])
        self.assertFalse(result.success)
        self.assertEqual(result.error_message, "API error")


class TestBatchQuestionResult(unittest.TestCase):
    """Test cases for BatchQuestionResult data structure."""
    
    def test_batch_question_result_creation(self):
        """Test creating BatchQuestionResult with all fields."""
        results = [
            QuestionResult(["Q1"], "chunk1", "id1", {}, "model", 1.0, True),
            QuestionResult(["Q2"], "chunk2", "id2", {}, "model", 1.5, True)
        ]
        
        batch_result = BatchQuestionResult(
            results=results,
            total_questions=2,
            successful_generations=2,
            failed_generations=0,
            total_time=2.5,
            average_time_per_chunk=1.25
        )
        
        self.assertEqual(len(batch_result.results), 2)
        self.assertEqual(batch_result.total_questions, 2)
        self.assertEqual(batch_result.successful_generations, 2)
        self.assertEqual(batch_result.failed_generations, 0)
        self.assertEqual(batch_result.total_time, 2.5)
        self.assertEqual(batch_result.average_time_per_chunk, 1.25)


class TestQuestionGeneratorInitialization(unittest.TestCase):
    """Test cases for QuestionGenerator initialization."""
    
    def test_init_with_defaults(self):
        """Test initialization with default parameters."""
        generator = QuestionGenerator()
        
        self.assertIsNotNone(generator.model_name)
        self.assertIsNotNone(generator.base_url)
        self.assertIsNotNone(generator.questions_per_chunk)
        self.assertIsNotNone(generator.max_question_length)
        self.assertIsNotNone(generator.temperature)
        self.assertIsNotNone(generator.max_tokens)
        self.assertIsNotNone(generator.prompt_template)
        
        # Check statistics initialization
        self.assertEqual(generator.total_chunks_processed, 0)
        self.assertEqual(generator.total_questions_generated, 0)
        self.assertEqual(generator.total_processing_time, 0.0)
        self.assertEqual(generator.total_errors, 0)
    
    def test_init_with_custom_params(self):
        """Test initialization with custom parameters."""
        generator = QuestionGenerator(
            model_name="custom_model",
            base_url="http://localhost:8080",
            questions_per_chunk=5,
            max_question_length=150,
            temperature=0.8,
            max_tokens=300,
            prompt_template="Custom prompt: {chunk}"
        )
        
        self.assertEqual(generator.model_name, "custom_model")
        self.assertEqual(generator.base_url, "http://localhost:8080")
        self.assertEqual(generator.questions_per_chunk, 5)
        self.assertEqual(generator.max_question_length, 150)
        self.assertEqual(generator.temperature, 0.8)
        self.assertEqual(generator.max_tokens, 300)
        self.assertEqual(generator.prompt_template, "Custom prompt: {chunk}")
    
    def test_url_construction(self):
        """Test URL construction for API endpoints."""
        generator = QuestionGenerator(base_url="http://localhost:11434")
        
        self.assertEqual(generator.generate_url, "http://localhost:11434/api/generate")
        self.assertEqual(generator.models_url, "http://localhost:11434/api/tags")


class TestOllamaConnection(unittest.TestCase):
    """Test cases for Ollama connection functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = QuestionGenerator()
    
    @patch('question_generator.aiohttp.ClientSession')
    async def test_check_ollama_connection_success(self, mock_session_class):
        """Test successful Ollama connection check."""
        # Mock successful response
        mock_response = AsyncMock()
        mock_response.status = 200
        
        mock_session = AsyncMock()
        mock_session.get.return_value.__aenter__.return_value = mock_response
        mock_session_class.return_value.__aenter__.return_value = mock_session
        
        result = await self.generator.check_ollama_connection()
        
        self.assertTrue(result)
        mock_session.get.assert_called_once_with(
            f"{self.generator.base_url}/api/tags",
            timeout=5
        )
    
    @patch('question_generator.aiohttp.ClientSession')
    async def test_check_ollama_connection_failure(self, mock_session_class):
        """Test failed Ollama connection check."""
        # Mock failed response
        mock_response = AsyncMock()
        mock_response.status = 500
        
        mock_session = AsyncMock()
        mock_session.get.return_value.__aenter__.return_value = mock_response
        mock_session_class.return_value.__aenter__.return_value = mock_session
        
        result = await self.generator.check_ollama_connection()
        
        self.assertFalse(result)
    
    @patch('question_generator.aiohttp.ClientSession')
    async def test_check_ollama_connection_exception(self, mock_session_class):
        """Test Ollama connection check with exception."""
        # Mock exception
        mock_session_class.side_effect = Exception("Connection failed")
        
        result = await self.generator.check_ollama_connection()
        
        self.assertFalse(result)
    
    @patch('question_generator.aiohttp.ClientSession')
    async def test_check_model_availability_success(self, mock_session_class):
        """Test successful model availability check."""
        # Mock successful response with model list
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json.return_value = {
            "models": [
                {"name": "gemma3:1b"},
                {"name": "llama2:7b"}
            ]
        }
        
        mock_session = AsyncMock()
        mock_session.get.return_value.__aenter__.return_value = mock_response
        mock_session_class.return_value.__aenter__.return_value = mock_session
        
        result = await self.generator.check_model_availability()
        
        self.assertTrue(result)
    
    @patch('question_generator.aiohttp.ClientSession')
    async def test_check_model_availability_model_not_found(self, mock_session_class):
        """Test model availability check with model not found."""
        # Mock response without the target model
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json.return_value = {
            "models": [
                {"name": "llama2:7b"}
            ]
        }
        
        mock_session = AsyncMock()
        mock_session.get.return_value.__aenter__.return_value = mock_response
        mock_session_class.return_value.__aenter__.return_value = mock_session
        
        result = await self.generator.check_model_availability()
        
        self.assertFalse(result)


class TestInputValidation(unittest.TestCase):
    """Test cases for input validation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = QuestionGenerator()
    
    def test_validate_chunk_valid(self):
        """Test chunk validation with valid input."""
        valid_chunk = "This is a valid text chunk with sufficient length for testing."
        
        # Should not raise an exception
        self.generator._validate_chunk(valid_chunk)
    
    def test_validate_chunk_invalid_types(self):
        """Test chunk validation with invalid types."""
        # Test with non-string input
        with self.assertRaises(ValueError) as context:
            self.generator._validate_chunk(123)
        self.assertIn("Chunk must be a string", str(context.exception))
    
    def test_validate_chunk_empty(self):
        """Test chunk validation with empty input."""
        # Test with empty string
        with self.assertRaises(ValueError) as context:
            self.generator._validate_chunk("")
        self.assertIn("Chunk cannot be empty", str(context.exception))
        
        # Test with whitespace-only string
        with self.assertRaises(ValueError) as context:
            self.generator._validate_chunk("   \n\t   ")
        self.assertIn("Chunk cannot be empty", str(context.exception))
    
    def test_validate_chunk_too_short(self):
        """Test chunk validation with text that's too short."""
        short_chunk = "Hi"
        
        with self.assertRaises(ValueError) as context:
            self.generator._validate_chunk(short_chunk)
        self.assertIn("Chunk too short", str(context.exception))
    
    def test_validate_chunk_too_long(self):
        """Test chunk validation with text that's too long."""
        long_chunk = "A" * 10001  # Exceeds max_chunk_length
        
        with self.assertRaises(ValueError) as context:
            self.generator._validate_chunk(long_chunk)
        self.assertIn("Chunk too long", str(context.exception))


class TestPromptPreparation(unittest.TestCase):
    """Test cases for prompt preparation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = QuestionGenerator()
    
    def test_prepare_prompt_normal_chunk(self):
        """Test prompt preparation with normal chunk."""
        chunk = "This is a normal length chunk for testing."
        prompt = self.generator._prepare_prompt(chunk)
        
        self.assertIn(chunk, prompt)
        self.assertIn("Generate exactly 3 questions", prompt)
    
    def test_prepare_prompt_long_chunk(self):
        """Test prompt preparation with long chunk."""
        long_chunk = "A" * 3000  # Longer than max_chunk_length
        prompt = self.generator._prepare_prompt(long_chunk)
        
        # Should be truncated
        self.assertLess(len(prompt), 3000)
        self.assertIn("...", prompt)
    
    def test_prepare_prompt_template_formatting(self):
        """Test prompt template formatting."""
        chunk = "Test chunk"
        prompt = self.generator._prepare_prompt(chunk)
        
        # Should contain the chunk in the template
        self.assertIn(chunk, prompt)
        # Should contain template instructions
        self.assertIn("Generate exactly 3 questions", prompt)


class TestQuestionParsing(unittest.TestCase):
    """Test cases for question parsing functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = QuestionGenerator()
    
    def test_parse_questions_numbered_format(self):
        """Test parsing questions in numbered format."""
        response_text = """
        1. What is machine learning?
        2. How does deep learning work?
        3. What are neural networks?
        """
        
        questions = self.generator._parse_questions(response_text)
        
        self.assertEqual(len(questions), 3)
        self.assertIn("What is machine learning?", questions)
        self.assertIn("How does deep learning work?", questions)
        self.assertIn("What are neural networks?", questions)
    
    def test_parse_questions_simple_format(self):
        """Test parsing questions in simple format."""
        response_text = """
        What is artificial intelligence?
        How do computers learn?
        What is natural language processing?
        """
        
        questions = self.generator._parse_questions(response_text)
        
        self.assertGreaterEqual(len(questions), 3)
        self.assertTrue(all("?" in q for q in questions))
    
    def test_parse_questions_mixed_format(self):
        """Test parsing questions in mixed format."""
        response_text = """
        Here are some questions:
        1. What is AI?
        How does ML work?
        What are the benefits of NLP?
        """
        
        questions = self.generator._parse_questions(response_text)
        
        self.assertGreater(len(questions), 0)
        self.assertTrue(all("?" in q for q in questions))
    
    def test_parse_questions_no_questions(self):
        """Test parsing with no questions in response."""
        response_text = "This is just some text without any questions."
        
        questions = self.generator._parse_questions(response_text)
        
        self.assertEqual(len(questions), 0)
    
    def test_parse_questions_duplicate_removal(self):
        """Test that duplicate questions are removed."""
        response_text = """
        1. What is machine learning?
        2. What is machine learning?
        3. How does AI work?
        """
        
        questions = self.generator._parse_questions(response_text)
        
        # Should remove duplicates
        self.assertEqual(len(questions), 2)
        self.assertEqual(questions.count("What is machine learning?"), 1)
    
    def test_parse_questions_length_validation(self):
        """Test that questions are validated for length."""
        response_text = """
        1. What is ML?
        2. This is a very long question that exceeds the maximum length limit and should be filtered out because it's too long?
        3. What is artificial intelligence?
        """
        
        questions = self.generator._parse_questions(response_text)
        
        # Should filter out questions that are too short or too long
        self.assertGreater(len(questions), 0)
        self.assertTrue(all(10 <= len(q) <= self.generator.max_question_length for q in questions))
    
    def test_parse_questions_question_mark_validation(self):
        """Test that questions end with question marks."""
        response_text = """
        1. What is machine learning
        2. How does AI work?
        3. What are neural networks
        """
        
        questions = self.generator._parse_questions(response_text)
        
        # All questions should end with question marks
        self.assertTrue(all(q.endswith("?") for q in questions))


class TestOllamaAPICall(unittest.TestCase):
    """Test cases for Ollama API call functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = QuestionGenerator()
    
    @patch('question_generator.aiohttp.ClientSession')
    async def test_call_ollama_api_success(self, mock_session_class):
        """Test successful Ollama API call."""
        # Mock successful response
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json.return_value = {
            "response": "1. What is machine learning?\n2. How does it work?\n3. What are its applications?"
        }
        
        mock_session = AsyncMock()
        mock_session.post.return_value.__aenter__.return_value = mock_response
        mock_session_class.return_value.__aenter__.return_value = mock_session
        
        questions = await self.generator._call_ollama_api("Test prompt")
        
        self.assertGreater(len(questions), 0)
        self.assertTrue(all("?" in q for q in questions))
        
        # Verify API call parameters
        mock_session.post.assert_called_once()
        call_args = mock_session.post.call_args
        self.assertEqual(call_args[0][0], self.generator.generate_url)
        
        payload = call_args[1]['json']
        self.assertEqual(payload['model'], self.generator.model_name)
        self.assertEqual(payload['prompt'], "Test prompt")
        self.assertFalse(payload['stream'])
    
    @patch('question_generator.aiohttp.ClientSession')
    async def test_call_ollama_api_failure(self, mock_session_class):
        """Test failed Ollama API call."""
        # Mock failed response
        mock_response = AsyncMock()
        mock_response.status = 500
        mock_response.text.return_value = "Internal server error"
        
        mock_session = AsyncMock()
        mock_session.post.return_value.__aenter__.return_value = mock_response
        mock_session_class.return_value.__aenter__.return_value = mock_session
        
        with self.assertRaises(Exception) as context:
            await self.generator._call_ollama_api("Test prompt")
        
        self.assertIn("Ollama API error 500", str(context.exception))
    
    @patch('question_generator.aiohttp.ClientSession')
    async def test_call_ollama_api_empty_response(self, mock_session_class):
        """Test Ollama API call with empty response."""
        # Mock empty response
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json.return_value = {"response": ""}
        
        mock_session = AsyncMock()
        mock_session.post.return_value.__aenter__.return_value = mock_response
        mock_session_class.return_value.__aenter__.return_value = mock_session
        
        with self.assertRaises(Exception) as context:
            await self.generator._call_ollama_api("Test prompt")
        
        self.assertIn("Empty response from Ollama", str(context.exception))


class TestQuestionGeneration(unittest.TestCase):
    """Test cases for question generation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = QuestionGenerator()
    
    @patch.object(QuestionGenerator, '_call_ollama_api')
    async def test_generate_questions_for_chunk_success(self, mock_api_call):
        """Test successful question generation for a chunk."""
        # Mock API response
        mock_api_call.return_value = [
            "What is machine learning?",
            "How does it work?",
            "What are its applications?"
        ]
        
        chunk = "Machine learning is a subset of artificial intelligence."
        result = await self.generator.generate_questions_for_chunk(chunk, "test_chunk")
        
        self.assertTrue(result.success)
        self.assertEqual(len(result.questions), 3)
        self.assertEqual(result.chunk_id, "test_chunk")
        self.assertEqual(result.source_chunk, chunk)
        self.assertGreater(result.generation_time, 0)
        self.assertIsNone(result.error_message)
        
        # Verify statistics were updated
        self.assertEqual(self.generator.total_chunks_processed, 1)
        self.assertEqual(self.generator.total_questions_generated, 3)
    
    @patch.object(QuestionGenerator, '_call_ollama_api')
    async def test_generate_questions_for_chunk_failure(self, mock_api_call):
        """Test failed question generation for a chunk."""
        # Mock API failure
        mock_api_call.side_effect = Exception("API error")
        
        chunk = "Machine learning is a subset of artificial intelligence."
        result = await self.generator.generate_questions_for_chunk(chunk, "test_chunk")
        
        self.assertFalse(result.success)
        self.assertEqual(len(result.questions), 0)
        self.assertEqual(result.chunk_id, "test_chunk")
        self.assertIn("API error", result.error_message)
        
        # Verify error statistics were updated
        self.assertEqual(self.generator.total_errors, 1)
    
    @patch.object(QuestionGenerator, '_call_ollama_api')
    async def test_generate_questions_for_chunk_retry(self, mock_api_call):
        """Test question generation with retry logic."""
        # Mock API failures followed by success
        mock_api_call.side_effect = [
            Exception("First failure"),
            Exception("Second failure"),
            ["What is machine learning?"]
        ]
        
        chunk = "Machine learning is a subset of artificial intelligence."
        result = await self.generator.generate_questions_for_chunk(chunk, "test_chunk", retry_attempts=3)
        
        self.assertTrue(result.success)
        self.assertEqual(len(result.questions), 1)
        self.assertEqual(mock_api_call.call_count, 3)
    
    def test_generate_questions_for_chunk_invalid_input(self):
        """Test question generation with invalid input."""
        async def run_test():
            chunk = ""  # Empty chunk
            result = await self.generator.generate_questions_for_chunk(chunk, "test_chunk")
            
            self.assertFalse(result.success)
            self.assertIn("Chunk cannot be empty", result.error_message)
        
        asyncio.run(run_test())


class TestBatchProcessing(unittest.TestCase):
    """Test cases for batch processing functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = QuestionGenerator()
    
    @patch.object(QuestionGenerator, 'generate_questions_for_chunk')
    async def test_generate_questions_batch_success(self, mock_generate):
        """Test successful batch question generation."""
        # Mock individual generation results
        mock_results = [
            QuestionResult(["Q1"], "chunk1", "id1", {}, "model", 1.0, True),
            QuestionResult(["Q2"], "chunk2", "id2", {}, "model", 1.5, True),
            QuestionResult(["Q3"], "chunk3", "id3", {}, "model", 1.2, True)
        ]
        mock_generate.side_effect = mock_results
        
        chunks = ["chunk1", "chunk2", "chunk3"]
        chunk_ids = ["id1", "id2", "id3"]
        
        batch_result = await self.generator.generate_questions_batch(chunks, chunk_ids, show_progress=False)
        
        self.assertEqual(len(batch_result.results), 3)
        self.assertEqual(batch_result.total_questions, 3)
        self.assertEqual(batch_result.successful_generations, 3)
        self.assertEqual(batch_result.failed_generations, 0)
        self.assertGreater(batch_result.total_time, 0)
    
    @patch.object(QuestionGenerator, 'generate_questions_for_chunk')
    async def test_generate_questions_batch_mixed_results(self, mock_generate):
        """Test batch generation with mixed success/failure results."""
        # Mock mixed results
        mock_results = [
            QuestionResult(["Q1"], "chunk1", "id1", {}, "model", 1.0, True),
            QuestionResult([], "chunk2", "id2", {}, "model", 1.5, False, "API error"),
            QuestionResult(["Q3"], "chunk3", "id3", {}, "model", 1.2, True)
        ]
        mock_generate.side_effect = mock_results
        
        chunks = ["chunk1", "chunk2", "chunk3"]
        
        batch_result = await self.generator.generate_questions_batch(chunks, show_progress=False)
        
        self.assertEqual(len(batch_result.results), 3)
        self.assertEqual(batch_result.total_questions, 2)  # Only successful generations
        self.assertEqual(batch_result.successful_generations, 2)
        self.assertEqual(batch_result.failed_generations, 1)
    
    def test_generate_questions_batch_empty_chunks(self):
        """Test batch generation with empty chunks list."""
        async def run_test():
            with self.assertRaises(ValueError) as context:
                await self.generator.generate_questions_batch([])
            
            self.assertIn("Chunks list cannot be empty", str(context.exception))
        
        asyncio.run(run_test())
    
    def test_generate_questions_batch_mismatched_ids(self):
        """Test batch generation with mismatched chunk IDs."""
        async def run_test():
            chunks = ["chunk1", "chunk2"]
            chunk_ids = ["id1"]  # Mismatched length
            
            with self.assertRaises(ValueError) as context:
                await self.generator.generate_questions_batch(chunks, chunk_ids)
            
            self.assertIn("Chunk IDs length must match chunks length", str(context.exception))
        
        asyncio.run(run_test())
    
    @patch.object(QuestionGenerator, 'generate_questions_for_chunk')
    async def test_generate_questions_batch_auto_ids(self, mock_generate):
        """Test batch generation with auto-generated chunk IDs."""
        # Mock results
        mock_results = [
            QuestionResult(["Q1"], "chunk1", "chunk_0000", {}, "model", 1.0, True),
            QuestionResult(["Q2"], "chunk2", "chunk_0001", {}, "model", 1.5, True)
        ]
        mock_generate.side_effect = mock_results
        
        chunks = ["chunk1", "chunk2"]
        
        batch_result = await self.generator.generate_questions_batch(chunks, show_progress=False)
        
        self.assertEqual(len(batch_result.results), 2)
        self.assertEqual(batch_result.results[0].chunk_id, "chunk_0000")
        self.assertEqual(batch_result.results[1].chunk_id, "chunk_0001")


class TestFileIO(unittest.TestCase):
    """Test cases for file I/O operations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = QuestionGenerator()
        
        # Create sample results
        self.sample_question_result = QuestionResult(
            questions=["What is AI?", "How does ML work?"],
            source_chunk="AI and ML are related fields.",
            chunk_id="test_chunk",
            metadata={"timestamp": 1234567890},
            model_name="gemma3:1b",
            generation_time=1.5,
            success=True
        )
        
        self.sample_batch_result = BatchQuestionResult(
            results=[self.sample_question_result],
            total_questions=2,
            successful_generations=1,
            failed_generations=0,
            total_time=1.5,
            average_time_per_chunk=1.5
        )
    
    def test_save_question_result(self):
        """Test saving a single QuestionResult."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_result.json"
            
            self.generator.save_question_results(self.sample_question_result, output_path)
            
            # Verify file was created
            self.assertTrue(output_path.exists())
            
            # Verify file content
            with open(output_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.assertEqual(data['questions'], ["What is AI?", "How does ML work?"])
            self.assertEqual(data['chunk_id'], "test_chunk")
            self.assertEqual(data['success'], True)
    
    def test_save_batch_question_result(self):
        """Test saving a BatchQuestionResult."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_batch.json"
            
            self.generator.save_question_results(self.sample_batch_result, output_path)
            
            # Verify file was created
            self.assertTrue(output_path.exists())
            
            # Verify file content
            with open(output_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.assertEqual(data['total_questions'], 2)
            self.assertEqual(data['successful_generations'], 1)
            self.assertEqual(len(data['results']), 1)
    
    def test_load_question_result(self):
        """Test loading a QuestionResult."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_result.json"
            
            # Save first
            self.generator.save_question_results(self.sample_question_result, output_path)
            
            # Load
            loaded_result = self.generator.load_question_results(output_path)
            
            self.assertIsInstance(loaded_result, QuestionResult)
            self.assertEqual(loaded_result.questions, self.sample_question_result.questions)
            self.assertEqual(loaded_result.chunk_id, self.sample_question_result.chunk_id)
            self.assertEqual(loaded_result.success, self.sample_question_result.success)
    
    def test_load_batch_question_result(self):
        """Test loading a BatchQuestionResult."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_batch.json"
            
            # Save first
            self.generator.save_question_results(self.sample_batch_result, output_path)
            
            # Load
            loaded_result = self.generator.load_question_results(output_path)
            
            self.assertIsInstance(loaded_result, BatchQuestionResult)
            self.assertEqual(loaded_result.total_questions, self.sample_batch_result.total_questions)
            self.assertEqual(loaded_result.successful_generations, self.sample_batch_result.successful_generations)
            self.assertEqual(len(loaded_result.results), len(self.sample_batch_result.results))


class TestStatistics(unittest.TestCase):
    """Test cases for statistics functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = QuestionGenerator()
        self.generator.total_chunks_processed = 10
        self.generator.total_questions_generated = 30
        self.generator.total_processing_time = 15.0
        self.generator.total_errors = 2
    
    def test_get_statistics(self):
        """Test getting processing statistics."""
        stats = self.generator.get_statistics()
        
        self.assertEqual(stats['total_chunks_processed'], 10)
        self.assertEqual(stats['total_questions_generated'], 30)
        self.assertEqual(stats['total_processing_time'], 15.0)
        self.assertEqual(stats['total_errors'], 2)
        self.assertEqual(stats['average_questions_per_chunk'], 3.0)
        self.assertEqual(stats['average_time_per_chunk'], 1.5)
        self.assertEqual(stats['success_rate'], 0.8)  # (10-2)/10
        self.assertIn('model_name', stats)
        self.assertIn('base_url', stats)
    
    def test_get_statistics_zero_processed(self):
        """Test statistics with zero processed chunks."""
        self.generator.total_chunks_processed = 0
        self.generator.total_questions_generated = 0
        self.generator.total_processing_time = 0.0
        self.generator.total_errors = 0
        
        stats = self.generator.get_statistics()
        
        self.assertEqual(stats['total_chunks_processed'], 0)
        self.assertEqual(stats['total_questions_generated'], 0)
        self.assertEqual(stats['total_processing_time'], 0.0)
        self.assertEqual(stats['total_errors'], 0)
        self.assertEqual(stats['average_questions_per_chunk'], 0.0)
        self.assertEqual(stats['average_time_per_chunk'], 0.0)
        self.assertEqual(stats['success_rate'], 0.0)


class TestIntegration(unittest.TestCase):
    """Integration tests for the question generator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = QuestionGenerator()
    
    @patch.object(QuestionGenerator, 'check_ollama_connection')
    @patch.object(QuestionGenerator, 'check_model_availability')
    @patch.object(QuestionGenerator, '_call_ollama_api')
    async def test_full_workflow(self, mock_api_call, mock_model_check, mock_connection_check):
        """Test the complete question generation workflow."""
        # Mock connection and model checks
        mock_connection_check.return_value = True
        mock_model_check.return_value = True
        
        # Mock API response
        mock_api_call.return_value = [
            "What is machine learning?",
            "How does it work?",
            "What are its applications?"
        ]
        
        # Test single chunk generation
        chunk = "Machine learning is a subset of artificial intelligence."
        result = await self.generator.generate_questions_for_chunk(chunk, "test_chunk")
        
        self.assertTrue(result.success)
        self.assertEqual(len(result.questions), 3)
        self.assertEqual(result.chunk_id, "test_chunk")
        
        # Test batch generation
        chunks = [chunk, "Deep learning uses neural networks."]
        batch_result = await self.generator.generate_questions_batch(chunks, show_progress=False)
        
        self.assertEqual(len(batch_result.results), 2)
        self.assertEqual(batch_result.total_questions, 6)  # 3 questions per chunk
        self.assertEqual(batch_result.successful_generations, 2)
        self.assertEqual(batch_result.failed_generations, 0)
        
        # Verify statistics
        stats = self.generator.get_statistics()
        self.assertEqual(stats['total_chunks_processed'], 3)  # 1 + 2 from batch
        self.assertEqual(stats['total_questions_generated'], 9)  # 3 + 6 from batch
    
    def test_error_handling_robustness(self):
        """Test error handling with various edge cases."""
        async def run_test():
            # Test with invalid chunk
            result = await self.generator.generate_questions_for_chunk("", "test_chunk")
            self.assertFalse(result.success)
            self.assertIn("Chunk cannot be empty", result.error_message)
            
            # Test with empty batch
            with self.assertRaises(ValueError):
                await self.generator.generate_questions_batch([])
        
        asyncio.run(run_test())


# Pytest fixtures for more advanced testing
@pytest.fixture
def sample_question_generator():
    """Fixture providing a sample QuestionGenerator instance."""
    return QuestionGenerator()


@pytest.fixture
def sample_question_result():
    """Fixture providing a sample QuestionResult instance."""
    return QuestionResult(
        questions=["What is AI?", "How does ML work?"],
        source_chunk="AI and ML are related fields.",
        chunk_id="test_chunk",
        metadata={},
        model_name="gemma3:1b",
        generation_time=1.5,
        success=True
    )


def test_generator_with_pytest(sample_question_generator):
    """Test QuestionGenerator using pytest."""
    assert sample_question_generator is not None
    assert sample_question_generator.model_name is not None
    assert sample_question_generator.base_url is not None


def test_question_result_with_pytest(sample_question_result):
    """Test QuestionResult using pytest."""
    assert sample_question_result.success is True
    assert len(sample_question_result.questions) == 2
    assert sample_question_result.chunk_id == "test_chunk"


@pytest.mark.asyncio
async def test_async_functionality():
    """Test async functionality using pytest."""
    generator = QuestionGenerator()
    
    # Test that async methods can be called
    with patch.object(generator, '_call_ollama_api') as mock_api:
        mock_api.return_value = ["Test question?"]
        
        result = await generator.generate_questions_for_chunk("Test chunk", "test_id")
        
        assert result.success is True
        assert len(result.questions) == 1


if __name__ == "__main__":
    # Run the unit tests
    unittest.main(verbosity=2)
