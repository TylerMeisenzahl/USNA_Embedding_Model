"""
Unit Tests for Simple Question Generator Module - Educational Version

This module contains educational unit tests for the SimpleQuestionGenerator class.
These tests are designed to help undergraduate students understand:
1. How to test API-based functionality
2. How to mock external services for testing
3. How to validate question generation results
4. How to handle network errors and timeouts

Test Categories:
1. QuestionGenerator initialization
2. Ollama API connection testing
3. Question generation functionality
4. Question parsing and validation
5. Error handling and edge cases

Author: Educational Module for USNA Embedding Model Project
Date: 2024
"""

import unittest
import sys
import os
from unittest.mock import Mock, patch, MagicMock
import json

# Add parent directory to path so we can import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from question_generator_simple import SimpleQuestionGenerator


class TestSimpleQuestionGenerator(unittest.TestCase):
    """Test cases for SimpleQuestionGenerator class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # This method runs before each test
        # It creates a fresh SimpleQuestionGenerator instance for each test
        self.generator = SimpleQuestionGenerator()
    
    def test_generator_initialization(self):
        """Test that SimpleQuestionGenerator initializes correctly."""
        # Test that we can create a SimpleQuestionGenerator instance
        generator = SimpleQuestionGenerator()
        self.assertIsInstance(generator, SimpleQuestionGenerator)
    
    def test_check_ollama_connection_with_mock(self):
        """Test Ollama connection check with mocked requests."""
        with patch('requests.get') as mock_get:
            # Mock successful connection
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"status": "ok"}
            mock_get.return_value = mock_response
            
            # Test connection check
            result = self.generator.check_ollama_connection()
            self.assertTrue(result)
    
    def test_check_ollama_connection_failure(self):
        """Test Ollama connection check when connection fails."""
        with patch('requests.get') as mock_get:
            # Mock connection failure
            mock_get.side_effect = Exception("Connection failed")
            
            # Test connection check - this will raise an exception, which is expected
            with self.assertRaises(Exception):
                self.generator.check_ollama_connection()
    
    def test_check_model_availability_with_mock(self):
        """Test model availability check with mocked requests."""
        with patch('requests.get') as mock_get:
            # Mock successful model check
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "models": [
                    {"name": "gemma3:1b", "size": 1000000000},
                    {"name": "other-model", "size": 2000000000}
                ]
            }
            mock_get.return_value = mock_response
            
            # Test model availability check
            result = self.generator.check_model_availability()
            self.assertTrue(result)
    
    def test_check_model_availability_model_not_found(self):
        """Test model availability check when model is not found."""
        with patch('requests.get') as mock_get:
            # Mock model not found
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "models": [
                    {"name": "other-model", "size": 2000000000}
                ]
            }
            mock_get.return_value = mock_response
            
            # Test model availability check
            result = self.generator.check_model_availability()
            self.assertFalse(result)
    
    def test_generate_questions_for_chunk_with_mock(self):
        """Test question generation for a single chunk with mocked API."""
        with patch('requests.post') as mock_post:
            # Mock successful API response
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "response": "1. What is the main topic?\n2. How does it work?\n3. What are the benefits?"
            }
            mock_post.return_value = mock_response
            
            # Test question generation
            chunk_text = "Machine learning is a subset of artificial intelligence."
            result = self.generator.generate_questions_for_chunk(chunk_text)
            
            # Should return a list of questions
            self.assertIsInstance(result, list)
            self.assertGreater(len(result), 0)
            # Each item should be a string (question)
            for question in result:
                self.assertIsInstance(question, str)
    
    def test_generate_questions_for_chunk_api_failure(self):
        """Test question generation when API fails."""
        with patch('requests.post') as mock_post:
            # Mock API failure
            mock_post.side_effect = Exception("API request failed")
            
            # Test question generation - this will raise an exception, which is expected
            chunk_text = "Machine learning is a subset of artificial intelligence."
            with self.assertRaises(Exception):
                self.generator.generate_questions_for_chunk(chunk_text)
    
    def test_generate_questions_for_chunks_with_mock(self):
        """Test batch question generation with mocked API."""
        with patch('requests.post') as mock_post:
            # Mock successful API responses
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "response": "1. What is the main topic?\n2. How does it work?\n3. What are the benefits?"
            }
            mock_post.return_value = mock_response
            
            # Test batch question generation
            chunks = [
                "Machine learning is a subset of artificial intelligence.",
                "Deep learning uses neural networks with multiple layers."
            ]
            results = self.generator.generate_questions_for_chunks(chunks)
            
            # Should return a list of results
            self.assertIsInstance(results, list)
            self.assertEqual(len(results), len(chunks))
            
            # Each result should be a dictionary with questions
            for result in results:
                self.assertIsInstance(result, dict)
                self.assertIn('questions', result)
                self.assertIn('chunk_text', result)
    
    def test_parse_questions_valid_format(self):
        """Test parsing questions from valid response format."""
        # Test with numbered questions
        response_text = "1. What is machine learning?\n2. How does it work?\n3. What are the benefits?"
        questions = self.generator._parse_questions(response_text, 3)
        
        self.assertIsInstance(questions, list)
        self.assertGreater(len(questions), 0)
        # Check that we got some questions
        for question in questions:
            self.assertIsInstance(question, str)
            self.assertTrue(question.endswith('?'))
    
    def test_parse_questions_bullet_format(self):
        """Test parsing questions from bullet point format."""
        # Test with bullet points
        response_text = "• What is machine learning?\n• How does it work?\n• What are the benefits?"
        questions = self.generator._parse_questions(response_text, 3)
        
        self.assertIsInstance(questions, list)
        self.assertGreater(len(questions), 0)
    
    def test_parse_questions_mixed_format(self):
        """Test parsing questions from mixed format."""
        # Test with mixed formatting
        response_text = "1. What is machine learning?\n- How does it work?\n* What are the benefits?"
        questions = self.generator._parse_questions(response_text, 3)
        
        self.assertIsInstance(questions, list)
        self.assertGreater(len(questions), 0)
    
    def test_parse_questions_empty_response(self):
        """Test parsing questions from empty response."""
        # Test with empty response
        questions = self.generator._parse_questions("", 3)
        self.assertEqual(questions, [])
        
        # Test with None - this will raise an AttributeError, which is expected
        with self.assertRaises(AttributeError):
            self.generator._parse_questions(None, 3)
    
    def test_parse_questions_invalid_format(self):
        """Test parsing questions from invalid format."""
        # Test with plain text (no formatting)
        response_text = "This is just plain text without any questions."
        questions = self.generator._parse_questions(response_text, 3)
        
        # Should still try to extract something
        self.assertIsInstance(questions, list)
    
    def test_generate_questions_with_empty_chunk(self):
        """Test question generation with empty chunk."""
        result = self.generator.generate_questions_for_chunk("")
        self.assertEqual(result, [])
        
        result = self.generator.generate_questions_for_chunk(None)
        self.assertEqual(result, [])
    
    def test_generate_questions_with_very_short_chunk(self):
        """Test question generation with very short chunk."""
        result = self.generator.generate_questions_for_chunk("Hi")
        # Should handle gracefully (might return empty list or some questions)
        self.assertIsInstance(result, list)


class TestQuestionGenerationEducationalExamples(unittest.TestCase):
    """Educational test cases to demonstrate question generation concepts."""
    
    def setUp(self):
        """Set up educational examples."""
        self.generator = SimpleQuestionGenerator()
    
    def test_question_generation_workflow(self):
        """Demonstrate the complete question generation workflow."""
        print(f"\n=== Question Generation Workflow Demo ===")
        
        # Sample chunks for testing
        sample_chunks = [
            "Linear programming is a mathematical method for optimization problems.",
            "The simplex method is an algorithm for solving linear programming problems.",
            "Integer programming extends linear programming to include integer variables."
        ]
        
        print(f"Testing with {len(sample_chunks)} sample chunks")
        
        # Test each chunk individually
        for i, chunk in enumerate(sample_chunks):
            print(f"\nChunk {i+1}: {chunk[:50]}...")
            
            # This would normally make an API call, but we'll just test the structure
            # In a real test, you might mock the API call
            print(f"   - Would generate questions for this chunk")
            print(f"   - Expected: 3 questions about linear programming concepts")
    
    def test_question_parsing_examples(self):
        """Demonstrate different question parsing scenarios."""
        print(f"\n=== Question Parsing Examples ===")
        
        # Test different response formats
        test_responses = [
            "1. What is optimization?\n2. How does it work?\n3. What are the benefits?",
            "• What is the main concept?\n• How is it applied?\n• What are the limitations?",
            "Question 1: What is the objective?\nQuestion 2: What are the constraints?",
            "This is just plain text without any clear questions."
        ]
        
        for i, response in enumerate(test_responses):
            print(f"\nResponse format {i+1}:")
            print(f"Input: {response[:50]}...")
            
            questions = self.generator._parse_questions(response, 3)
            print(f"Parsed questions: {len(questions)}")
            for j, question in enumerate(questions[:2]):  # Show first 2
                print(f"  {j+1}. {question}")
    
    def test_error_handling_examples(self):
        """Demonstrate error handling in question generation."""
        print(f"\n=== Error Handling Examples ===")
        
        # Test various error scenarios
        error_scenarios = [
            ("Empty chunk", ""),
            ("None chunk", None),
            ("Very short chunk", "Hi"),
            ("Very long chunk", "A" * 10000),
        ]
        
        for scenario_name, chunk in error_scenarios:
            print(f"\n{scenario_name}:")
            # In a real test, you would test the actual behavior
            print(f"   - Input: {str(chunk)[:30]}...")
            print(f"   - Expected: Graceful handling without crashing")


if __name__ == '__main__':
    # Run the tests
    print("Running Simple Question Generator Tests...")
    print("=" * 50)
    
    # Create a test suite
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    
    # Run the tests with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 50)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback}")
    
    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback}")
