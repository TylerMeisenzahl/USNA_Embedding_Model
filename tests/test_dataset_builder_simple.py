"""
Unit Tests for Simple Dataset Builder Module - Educational Version

This module contains educational unit tests for the SimpleDatasetBuilder class.
These tests are designed to help undergraduate students understand:
1. How to test data processing and manipulation functionality
2. How to validate dataset creation and file I/O operations
3. How to test pandas DataFrame operations
4. How to handle data validation and error cases

Test Categories:
1. DatasetBuilder initialization
2. Query-passage pair creation
3. Triplet dataset creation
4. File I/O operations (save/load)
5. Pandas DataFrame conversion
6. Data validation and error handling

Author: Educational Module for USNA Embedding Model Project
Date: 2024
"""

import unittest
import tempfile
import os
import sys
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Add parent directory to path so we can import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset_builder_simple import SimpleDatasetBuilder


class TestSimpleDatasetBuilder(unittest.TestCase):
    """Test cases for SimpleDatasetBuilder class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # Create a temporary directory for test outputs
        self.temp_dir = tempfile.mkdtemp()
        self.builder = SimpleDatasetBuilder(output_dir=Path(self.temp_dir))
        
        # Sample data for testing
        self.sample_chunks = [
            "Linear programming is a mathematical optimization method.",
            "The simplex algorithm solves linear programming problems efficiently.",
            "Integer programming extends linear programming with integer constraints."
        ]
        
        self.sample_questions = [
            ["What is linear programming?", "How does optimization work?"],
            ["What is the simplex algorithm?", "How does it solve problems?"],
            ["What is integer programming?", "How does it extend linear programming?"]
        ]
        
        self.sample_chunk_ids = ["chunk_001", "chunk_002", "chunk_003"]
        
        self.sample_embeddings = [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5, 0.6],
            [0.3, 0.4, 0.5, 0.6, 0.7]
        ]
    
    def tearDown(self):
        """Clean up after each test."""
        # Remove temporary directory and its contents
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_builder_initialization(self):
        """Test that SimpleDatasetBuilder initializes correctly."""
        # Test with custom output directory
        builder = SimpleDatasetBuilder(output_dir=Path(self.temp_dir))
        self.assertIsInstance(builder, SimpleDatasetBuilder)
        self.assertEqual(builder.output_dir, Path(self.temp_dir))
        
        # Test with default output directory
        builder_default = SimpleDatasetBuilder()
        self.assertIsInstance(builder_default, SimpleDatasetBuilder)
        self.assertEqual(builder_default.output_dir, Path("data/processed"))
    
    def test_create_query_passage_pairs_basic(self):
        """Test basic query-passage pair creation."""
        result = self.builder.create_query_passage_pairs(
            chunks=self.sample_chunks,
            questions=self.sample_questions,
            chunk_ids=self.sample_chunk_ids,
            embeddings=self.sample_embeddings
        )
        
        # Should return a dictionary with the results
        self.assertIsInstance(result, dict)
        self.assertIn('data', result)
        self.assertIn('total_pairs', result)
        
        # Check the data structure
        data = result['data']
        self.assertIsInstance(data, list)
        self.assertGreater(len(data), 0)
        
        # Check that we have query-passage pairs
        for pair in data:
            self.assertIn('query', pair)
            self.assertIn('passage', pair)
            self.assertIn('label', pair)
            self.assertIn('chunk_id', pair)
    
    def test_create_query_passage_pairs_with_negative_sampling(self):
        """Test query-passage pair creation with negative sampling."""
        result = self.builder.create_query_passage_pairs(
            chunks=self.sample_chunks,
            questions=self.sample_questions,
            chunk_ids=self.sample_chunk_ids,
            embeddings=self.sample_embeddings
        )
        
        # Should have more negative pairs than positive pairs
        data = result['data']
        positive_pairs = [p for p in data if p['label'] == 1]
        negative_pairs = [p for p in data if p['label'] == 0]
        
        self.assertGreater(len(negative_pairs), len(positive_pairs))
        self.assertGreater(len(negative_pairs), 0)
        self.assertGreater(len(positive_pairs), 0)
    
    def test_create_query_passage_pairs_empty_input(self):
        """Test query-passage pair creation with empty inputs."""
        result = self.builder.create_query_passage_pairs(
            chunks=[],
            questions=[],
            chunk_ids=[],
            embeddings=[]
        )
        
        # Should return empty data
        self.assertIsInstance(result, dict)
        self.assertEqual(result['data'], [])
        self.assertEqual(result['total_pairs'], 0)
    
    def test_create_query_passage_pairs_mismatched_inputs(self):
        """Test query-passage pair creation with mismatched input lengths."""
        # Test with different lengths
        result = self.builder.create_query_passage_pairs(
            chunks=self.sample_chunks[:2],  # 2 chunks
            questions=self.sample_questions,  # 3 question lists
            chunk_ids=self.sample_chunk_ids[:2],  # 2 chunk IDs
            embeddings=self.sample_embeddings  # 3 embeddings
        )
        
        # Should handle gracefully and use the minimum length
        self.assertIsInstance(result, dict)
        self.assertIsInstance(result['data'], list)
    
    def test_create_triplets_basic(self):
        """Test basic triplet dataset creation."""
        result = self.builder.create_triplets(
            chunks=self.sample_chunks,
            questions=self.sample_questions,
            chunk_ids=self.sample_chunk_ids,
            embeddings=self.sample_embeddings
        )
        
        # Should return a dictionary with the results
        self.assertIsInstance(result, dict)
        self.assertIn('data', result)
        self.assertIn('total_triplets', result)
        
        # Check the data structure
        data = result['data']
        self.assertIsInstance(data, list)
        self.assertGreater(len(data), 0)
        
        # Check that we have triplets
        for triplet in data:
            self.assertIn('anchor', triplet)
            self.assertIn('positive', triplet)
            self.assertIn('negative', triplet)
            self.assertIn('chunk_id', triplet)
            self.assertIn('triplet_id', triplet)
    
    def test_create_triplets_empty_input(self):
        """Test triplet creation with empty inputs."""
        result = self.builder.create_triplets(
            chunks=[],
            questions=[],
            chunk_ids=[],
            embeddings=[]
        )
        
        # Should return empty data
        self.assertIsInstance(result, dict)
        self.assertEqual(result['data'], [])
        self.assertEqual(result['total_triplets'], 0)
    
    def test_save_dataset(self):
        """Test saving dataset to file."""
        # Create some test data
        test_data = [
            {"query": "What is optimization?", "passage": "Optimization is...", "label": 1},
            {"query": "How does it work?", "passage": "It works by...", "label": 0}
        ]
        
        # Save the dataset
        file_path = self.builder.save_dataset(test_data, "test_dataset.json")
        
        # Check that file was created
        self.assertTrue(os.path.exists(file_path))
        
        # Check file contents
        with open(file_path, 'r') as f:
            loaded_data = json.load(f)
        
        self.assertEqual(len(loaded_data), len(test_data))
        self.assertEqual(loaded_data[0]['query'], "What is optimization?")
    
    def test_load_dataset(self):
        """Test loading dataset from file."""
        # Create a test file
        test_data = [
            {"query": "What is linear programming?", "passage": "Linear programming is...", "label": 1},
            {"query": "What is the simplex method?", "passage": "The simplex method is...", "label": 0}
        ]
        
        test_file = os.path.join(self.temp_dir, "test_load.json")
        with open(test_file, 'w') as f:
            json.dump(test_data, f)
        
        # Load the dataset - need to pass filename without extension
        loaded_data = self.builder.load_dataset("test_load")
        
        # Check that data was loaded correctly
        self.assertEqual(len(loaded_data), len(test_data))
        self.assertEqual(loaded_data[0]['query'], "What is linear programming?")
    
    def test_load_dataset_nonexistent_file(self):
        """Test loading dataset from non-existent file."""
        with self.assertRaises(FileNotFoundError):
            self.builder.load_dataset("nonexistent_file")
    
    def test_create_pandas_dataframe(self):
        """Test creating pandas DataFrame from dataset."""
        # Create test data
        test_data = [
            {
                "query": "What is optimization?", 
                "passage": "Optimization is...", 
                "label": 1, 
                "chunk_id": 0, 
                "query_id": "test_q_00",
                "metadata": {"chunk_index": 0, "question_index": 0, "pair_type": "positive"}
            },
            {
                "query": "How does it work?", 
                "passage": "It works by...", 
                "label": 0, 
                "chunk_id": 1, 
                "query_id": "test_q_01",
                "metadata": {"chunk_index": 1, "question_index": 0, "pair_type": "negative"}
            }
        ]
        
        # Create DataFrame - need to pass as dictionary with required keys
        dataset_dict = {
            'data': test_data,
            'dataset_type': 'query_passage',
            'creation_time': '2024-01-01T00:00:00'
        }
        df = self.builder.create_pandas_dataframe(dataset_dict)
        
        # Check DataFrame properties
        self.assertEqual(len(df), len(test_data))
        self.assertIn('query', df.columns)
        self.assertIn('passage', df.columns)
        self.assertIn('label', df.columns)
        self.assertIn('chunk_id', df.columns)
    
    def test_create_pandas_dataframe_empty_data(self):
        """Test creating pandas DataFrame from empty data."""
        df = self.builder.create_pandas_dataframe({
            'data': [],
            'dataset_type': 'query_passage',
            'creation_time': '2024-01-01T00:00:00'
        })
        
        # Should return empty DataFrame
        self.assertEqual(len(df), 0)
    
    def test_get_dataset_summary(self):
        """Test getting dataset summary statistics."""
        # Create test data
        test_data = [
            {"query": "What is optimization?", "passage": "Optimization is...", "label": 1},
            {"query": "How does it work?", "passage": "It works by...", "label": 0},
            {"query": "What are the benefits?", "passage": "The benefits are...", "label": 0}
        ]
        
        # Get summary - need to pass as dictionary with required keys
        dataset_dict = {
            'data': test_data,
            'dataset_type': 'query_passage',
            'creation_time': '2024-01-01T00:00:00',
            'chunks_used': 3,
            'total_questions': 3,
            'positive_pairs': 1,
            'negative_pairs': 2
        }
        summary = self.builder.get_dataset_summary(dataset_dict)
        
        # Check summary structure
        self.assertIsInstance(summary, dict)
        self.assertIn('total_items', summary)
        self.assertIn('positive_pairs', summary)
        self.assertIn('negative_pairs', summary)
        self.assertIn('chunks_used', summary)
        self.assertIn('total_questions', summary)
        
        # Check values
        self.assertEqual(summary['total_items'], 3)
        self.assertEqual(summary['positive_pairs'], 1)
        self.assertEqual(summary['negative_pairs'], 2)
    
    def test_get_dataset_summary_empty_data(self):
        """Test getting summary for empty dataset."""
        summary = self.builder.get_dataset_summary({
            'data': [],
            'dataset_type': 'query_passage',
            'creation_time': '2024-01-01T00:00:00',
            'chunks_used': 0,
            'total_questions': 0
        })
        
        # Should return summary with zeros
        self.assertEqual(summary['total_items'], 0)
        self.assertEqual(summary['positive_pairs'], 0)
        self.assertEqual(summary['negative_pairs'], 0)


class TestDatasetBuilderEducationalExamples(unittest.TestCase):
    """Educational test cases to demonstrate dataset building concepts."""
    
    def setUp(self):
        """Set up educational examples."""
        self.temp_dir = tempfile.mkdtemp()
        self.builder = SimpleDatasetBuilder(output_dir=Path(self.temp_dir))
    
    def tearDown(self):
        """Clean up after each test."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_dataset_building_workflow(self):
        """Demonstrate the complete dataset building workflow."""
        print(f"\n=== Dataset Building Workflow Demo ===")
        
        # Sample data
        chunks = [
            "Linear programming is a mathematical method for optimization.",
            "The simplex algorithm is used to solve linear programming problems."
        ]
        
        questions = [
            ["What is linear programming?", "What is optimization?"],
            ["What is the simplex algorithm?", "How does it solve problems?"]
        ]
        
        embeddings = [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5, 0.6]
        ]
        
        print(f"Input data:")
        print(f"  - Chunks: {len(chunks)}")
        print(f"  - Questions: {len(questions)}")
        print(f"  - Embeddings: {len(embeddings)}")
        
        # Step 1: Create query-passage pairs
        print(f"\nStep 1: Creating query-passage pairs...")
        chunk_ids = ["chunk_001", "chunk_002"]
        pairs_result = self.builder.create_query_passage_pairs(chunks, questions, chunk_ids, embeddings)
        
        print(f"  - Created {pairs_result['total_pairs']} pairs")
        print(f"  - Positive pairs: {pairs_result['positive_pairs']}")
        print(f"  - Negative pairs: {pairs_result['negative_pairs']}")
        
        # Step 2: Create triplets
        print(f"\nStep 2: Creating triplets...")
        triplets_result = self.builder.create_triplets(chunks, questions, chunk_ids, embeddings)
        
        print(f"  - Created {triplets_result['total_triplets']} triplets")
        
        # Step 3: Save datasets
        print(f"\nStep 3: Saving datasets...")
        pairs_file = self.builder.save_dataset(pairs_result, "query_passage_pairs")
        triplets_file = self.builder.save_dataset(triplets_result, "triplets")
        
        print(f"  - Saved pairs to: {pairs_file}")
        print(f"  - Saved triplets to: {triplets_file}")
        
        # Step 4: Create pandas DataFrame
        print(f"\nStep 4: Creating pandas DataFrame...")
        df = self.builder.create_pandas_dataframe(pairs_result)
        
        print(f"  - DataFrame shape: {df.shape}")
        print(f"  - Columns: {list(df.columns)}")
    
    def test_data_validation_concepts(self):
        """Demonstrate data validation concepts."""
        print(f"\n=== Data Validation Concepts ===")
        
        # Test with mismatched data lengths
        chunks = ["Chunk 1", "Chunk 2"]
        questions = [["Q1"], ["Q2"], ["Q3"]]  # 3 question lists
        embeddings = [[0.1, 0.2], [0.3, 0.4]]  # 2 embeddings
        
        print(f"Testing with mismatched data lengths:")
        print(f"  - Chunks: {len(chunks)}")
        print(f"  - Questions: {len(questions)}")
        print(f"  - Embeddings: {len(embeddings)}")
        
        # This should handle gracefully
        chunk_ids = ["chunk_1", "chunk_2"]
        result = self.builder.create_query_passage_pairs(chunks, questions, chunk_ids, embeddings)
        print(f"  - Result: {result['total_pairs']} pairs created")
        
        # Test with empty data
        print(f"\nTesting with empty data:")
        empty_result = self.builder.create_query_passage_pairs([], [], [], [])
        print(f"  - Empty result: {empty_result['total_pairs']} pairs")
    
    def test_machine_learning_concepts(self):
        """Demonstrate machine learning concepts in dataset building."""
        print(f"\n=== Machine Learning Concepts ===")
        
        # Create sample data
        chunks = [
            "Linear programming is an optimization technique.",
            "Integer programming adds integer constraints.",
            "Non-linear programming handles non-linear objectives."
        ]
        
        questions = [
            ["What is linear programming?", "What is optimization?"],
            ["What is integer programming?", "What are integer constraints?"],
            ["What is non-linear programming?", "What are non-linear objectives?"]
        ]
        
        embeddings = [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5, 0.6],
            [0.3, 0.4, 0.5, 0.6, 0.7]
        ]
        
        # Create query-passage pairs (supervised learning)
        print(f"Supervised Learning Dataset (Query-Passage Pairs):")
        chunk_ids = ["chunk_001", "chunk_002", "chunk_003"]
        pairs_result = self.builder.create_query_passage_pairs(chunks, questions, chunk_ids, embeddings)
        
        print(f"  - Total pairs: {pairs_result['total_pairs']}")
        print(f"  - Positive pairs: {pairs_result['positive_pairs']}")
        print(f"  - Negative pairs: {pairs_result['negative_pairs']}")
        print(f"  - Use case: Train models to predict if query-passage pairs are relevant")
        
        # Create triplets (contrastive learning)
        print(f"\nContrastive Learning Dataset (Triplets):")
        triplets_result = self.builder.create_triplets(chunks, questions, chunk_ids, embeddings)
        
        print(f"  - Total triplets: {triplets_result['total_triplets']}")
        print(f"  - Use case: Train models to learn embeddings where similar items are close")
        print(f"  - Structure: (anchor, positive, negative) where positive is more similar to anchor than negative")


if __name__ == '__main__':
    # Run the tests
    print("Running Simple Dataset Builder Tests...")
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
