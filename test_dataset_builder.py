"""
Unit Tests for Dataset Builder Module

This module contains comprehensive unit tests for the DatasetBuilder class
and related functionality including dataset creation, negative sampling,
data splitting, validation, and export operations.

Test Categories:
1. DatasetBuilder initialization and configuration
2. Query-passage pair dataset creation
3. Triplet dataset creation
4. Negative sampling strategies
5. Dataset splitting functionality
6. Dataset validation and quality checks
7. Export operations (JSON, CSV, HuggingFace)
8. Error handling and edge cases
9. Integration tests

Author: AI Assistant
Date: 2024
"""

import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from typing import List, Dict, Any

import pandas as pd
import numpy as np
import pytest

# Import the modules under test
from dataset_builder import (
    DatasetBuilder,
    QueryPassagePair,
    Triplet,
    DatasetResult
)


class TestQueryPassagePair(unittest.TestCase):
    """Test cases for QueryPassagePair data structure."""
    
    def test_query_passage_pair_creation(self):
        """Test creating QueryPassagePair with all fields."""
        pair = QueryPassagePair(
            query="What is machine learning?",
            passage="Machine learning is a subset of AI.",
            label=1,
            chunk_id="chunk_001",
            query_id="chunk_001_q_00",
            metadata={"chunk_index": 0, "question_index": 0}
        )
        
        self.assertEqual(pair.query, "What is machine learning?")
        self.assertEqual(pair.passage, "Machine learning is a subset of AI.")
        self.assertEqual(pair.label, 1)
        self.assertEqual(pair.chunk_id, "chunk_001")
        self.assertEqual(pair.query_id, "chunk_001_q_00")
        self.assertEqual(pair.metadata["chunk_index"], 0)
    
    def test_query_passage_pair_negative(self):
        """Test creating negative QueryPassagePair."""
        pair = QueryPassagePair(
            query="What is machine learning?",
            passage="This is about cooking recipes.",
            label=0,
            chunk_id="chunk_001",
            query_id="chunk_001_q_00_neg",
            metadata={"pair_type": "negative"}
        )
        
        self.assertEqual(pair.label, 0)
        self.assertEqual(pair.metadata["pair_type"], "negative")


class TestTriplet(unittest.TestCase):
    """Test cases for Triplet data structure."""
    
    def test_triplet_creation(self):
        """Test creating Triplet with all fields."""
        triplet = Triplet(
            anchor="What is machine learning?",
            positive="Machine learning is a subset of AI.",
            negative="This is about cooking recipes.",
            anchor_id="chunk_001_q_00",
            positive_id="chunk_001",
            negative_id="chunk_002",
            metadata={"chunk_index": 0, "question_index": 0}
        )
        
        self.assertEqual(triplet.anchor, "What is machine learning?")
        self.assertEqual(triplet.positive, "Machine learning is a subset of AI.")
        self.assertEqual(triplet.negative, "This is about cooking recipes.")
        self.assertEqual(triplet.anchor_id, "chunk_001_q_00")
        self.assertEqual(triplet.positive_id, "chunk_001")
        self.assertEqual(triplet.negative_id, "chunk_002")


class TestDatasetResult(unittest.TestCase):
    """Test cases for DatasetResult data structure."""
    
    def test_dataset_result_creation(self):
        """Test creating DatasetResult with all fields."""
        pairs = [
            QueryPassagePair("Q1", "P1", 1, "C1", "Q1", {}),
            QueryPassagePair("Q2", "P2", 0, "C2", "Q2", {})
        ]
        
        result = DatasetResult(
            dataset_type="query_passage",
            data=pairs,
            total_items=2,
            positive_items=1,
            negative_items=1,
            metadata={"creation_timestamp": 1234567890},
            creation_time=1.5
        )
        
        self.assertEqual(result.dataset_type, "query_passage")
        self.assertEqual(len(result.data), 2)
        self.assertEqual(result.total_items, 2)
        self.assertEqual(result.positive_items, 1)
        self.assertEqual(result.negative_items, 1)
        self.assertEqual(result.creation_time, 1.5)


class TestDatasetBuilderInitialization(unittest.TestCase):
    """Test cases for DatasetBuilder initialization."""
    
    def test_init_with_defaults(self):
        """Test initialization with default parameters."""
        builder = DatasetBuilder()
        
        self.assertIsNotNone(builder.train_split)
        self.assertIsNotNone(builder.val_split)
        self.assertIsNotNone(builder.random_seed)
        self.assertIsNotNone(builder.shuffle)
        self.assertIsNotNone(builder.num_negatives_per_positive)
        self.assertIsNotNone(builder.hard_negative_mining)
        self.assertIsNotNone(builder.negative_sampling_strategy)
    
    def test_init_with_custom_params(self):
        """Test initialization with custom parameters."""
        builder = DatasetBuilder(
            train_split=0.7,
            val_split=0.3,
            random_seed=123,
            shuffle=False
        )
        
        self.assertEqual(builder.train_split, 0.7)
        self.assertEqual(builder.val_split, 0.3)
        self.assertEqual(builder.random_seed, 123)
        self.assertFalse(builder.shuffle)
    
    def test_random_seed_setting(self):
        """Test that random seed is properly set."""
        builder = DatasetBuilder(random_seed=42)
        
        # The random seed should be set (we can't directly test random state)
        self.assertEqual(builder.random_seed, 42)


class TestInputValidation(unittest.TestCase):
    """Test cases for input validation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
    
    def test_validate_inputs_valid(self):
        """Test input validation with valid inputs."""
        chunks = ["chunk1", "chunk2"]
        questions = [["q1", "q2"], ["q3", "q4"]]
        chunk_ids = ["id1", "id2"]
        embeddings = [np.array([1, 2, 3]), np.array([4, 5, 6])]
        
        # Should not raise an exception
        self.builder._validate_inputs(chunks, questions, chunk_ids, embeddings)
    
    def test_validate_inputs_empty_chunks(self):
        """Test input validation with empty chunks."""
        with self.assertRaises(ValueError) as context:
            self.builder._validate_inputs([], [], [], [])
        
        self.assertIn("Chunks list cannot be empty", str(context.exception))
    
    def test_validate_inputs_length_mismatch(self):
        """Test input validation with length mismatches."""
        chunks = ["chunk1", "chunk2"]
        questions = [["q1"]]  # Different length
        chunk_ids = ["id1", "id2"]
        
        with self.assertRaises(ValueError) as context:
            self.builder._validate_inputs(chunks, questions, chunk_ids)
        
        self.assertIn("Chunks and questions lists must have the same length", str(context.exception))
    
    def test_validate_inputs_embeddings_mismatch(self):
        """Test input validation with embeddings length mismatch."""
        chunks = ["chunk1", "chunk2"]
        questions = [["q1"], ["q2"]]
        chunk_ids = ["id1", "id2"]
        embeddings = [np.array([1, 2, 3])]  # Different length
        
        with self.assertRaises(ValueError) as context:
            self.builder._validate_inputs(chunks, questions, chunk_ids, embeddings)
        
        self.assertIn("Embeddings list must have the same length as chunks", str(context.exception))
    
    def test_validate_inputs_empty_chunk(self):
        """Test input validation with empty chunk."""
        chunks = ["", "chunk2"]
        questions = [["q1"], ["q2"]]
        chunk_ids = ["id1", "id2"]
        
        with self.assertRaises(ValueError) as context:
            self.builder._validate_inputs(chunks, questions, chunk_ids)
        
        self.assertIn("Chunk at index 0 must be a non-empty string", str(context.exception))
    
    def test_validate_inputs_empty_questions(self):
        """Test input validation with empty questions."""
        chunks = ["chunk1", "chunk2"]
        questions = [[], ["q2"]]  # Empty questions list
        chunk_ids = ["id1", "id2"]
        
        with self.assertRaises(ValueError) as context:
            self.builder._validate_inputs(chunks, questions, chunk_ids)
        
        self.assertIn("Questions at index 0 cannot be empty", str(context.exception))
    
    def test_validate_inputs_empty_question(self):
        """Test input validation with empty question."""
        chunks = ["chunk1", "chunk2"]
        questions = [["", "q2"], ["q3"]]  # Empty question string
        chunk_ids = ["id1", "id2"]
        
        with self.assertRaises(ValueError) as context:
            self.builder._validate_inputs(chunks, questions, chunk_ids)
        
        self.assertIn("Question at index 0,0 must be a non-empty string", str(context.exception))


class TestPositivePairCreation(unittest.TestCase):
    """Test cases for positive pair creation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
    
    def test_create_positive_pairs(self):
        """Test creating positive pairs for a chunk."""
        chunk = "Machine learning is a subset of AI."
        questions = ["What is machine learning?", "How does ML work?"]
        chunk_id = "chunk_001"
        chunk_index = 0
        
        pairs = self.builder._create_positive_pairs(chunk, questions, chunk_id, chunk_index)
        
        self.assertEqual(len(pairs), 2)
        
        # Check first pair
        self.assertEqual(pairs[0].query, "What is machine learning?")
        self.assertEqual(pairs[0].passage, chunk)
        self.assertEqual(pairs[0].label, 1)
        self.assertEqual(pairs[0].chunk_id, chunk_id)
        self.assertEqual(pairs[0].query_id, "chunk_001_q_00")
        self.assertEqual(pairs[0].metadata["chunk_index"], 0)
        self.assertEqual(pairs[0].metadata["question_index"], 0)
        
        # Check second pair
        self.assertEqual(pairs[1].query, "How does ML work?")
        self.assertEqual(pairs[1].query_id, "chunk_001_q_01")
        self.assertEqual(pairs[1].metadata["question_index"], 1)
    
    def test_create_positive_pairs_single_question(self):
        """Test creating positive pairs with single question."""
        chunk = "Test chunk"
        questions = ["Single question?"]
        chunk_id = "chunk_002"
        
        pairs = self.builder._create_positive_pairs(chunk, questions, chunk_id, 1)
        
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].query, "Single question?")
        self.assertEqual(pairs[0].query_id, "chunk_002_q_00")


class TestNegativeSampling(unittest.TestCase):
    """Test cases for negative sampling functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
        self.builder.num_negatives_per_positive = 2
    
    def test_random_negative_selection(self):
        """Test random negative chunk selection."""
        chunk_index = 0
        total_chunks = 5
        
        negatives = self.builder._random_negative_selection(chunk_index, total_chunks)
        
        self.assertEqual(len(negatives), 2)  # num_negatives_per_positive
        self.assertNotIn(chunk_index, negatives)  # Should not include current chunk
        self.assertTrue(all(0 <= idx < total_chunks for idx in negatives))
    
    def test_random_negative_selection_limited_options(self):
        """Test random negative selection with limited options."""
        chunk_index = 0
        total_chunks = 2  # Only one other chunk available
        
        negatives = self.builder._random_negative_selection(chunk_index, total_chunks)
        
        self.assertEqual(len(negatives), 1)  # Only one available
        self.assertEqual(negatives[0], 1)  # Only option is index 1
    
    def test_hard_negative_selection(self):
        """Test hard negative selection based on similarity."""
        chunk_index = 0
        embeddings = [
            np.array([1.0, 0.0, 0.0]),  # Current chunk
            np.array([0.9, 0.1, 0.0]),  # Similar (should be selected)
            np.array([0.1, 0.9, 0.0]),  # Less similar
            np.array([0.0, 0.0, 1.0])   # Very different
        ]
        
        negatives = self.builder._hard_negative_selection(chunk_index, embeddings)
        
        self.assertEqual(len(negatives), 2)
        # Should select most similar chunks (indices 1 and 2)
        self.assertIn(1, negatives)
        self.assertIn(2, negatives)
    
    def test_select_negative_chunks_random_strategy(self):
        """Test negative chunk selection with random strategy."""
        self.builder.negative_sampling_strategy = "random"
        
        chunk_index = 0
        all_chunks = ["chunk1", "chunk2", "chunk3", "chunk4"]
        embeddings = [np.random.randn(10) for _ in all_chunks]
        
        negatives = self.builder._select_negative_chunks(chunk_index, all_chunks, embeddings)
        
        self.assertEqual(len(negatives), 2)
        self.assertNotIn(chunk_index, negatives)
    
    def test_select_negative_chunks_hard_strategy(self):
        """Test negative chunk selection with hard strategy."""
        self.builder.negative_sampling_strategy = "hard"
        
        chunk_index = 0
        all_chunks = ["chunk1", "chunk2", "chunk3"]
        embeddings = [
            np.array([1.0, 0.0]),  # Current chunk
            np.array([0.9, 0.1]),  # Similar
            np.array([0.1, 0.9])   # Less similar
        ]
        
        negatives = self.builder._select_negative_chunks(chunk_index, all_chunks, embeddings)
        
        self.assertEqual(len(negatives), 2)
        self.assertNotIn(chunk_index, negatives)


class TestNegativePairCreation(unittest.TestCase):
    """Test cases for negative pair creation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
        self.builder.num_negatives_per_positive = 1
    
    def test_create_negative_pairs(self):
        """Test creating negative pairs for a chunk."""
        questions = ["What is ML?"]
        chunk_id = "chunk_001"
        chunk_index = 0
        all_chunks = ["chunk1", "chunk2", "chunk3"]
        all_chunk_ids = ["id1", "id2", "id3"]
        embeddings = [np.random.randn(10) for _ in all_chunks]
        
        negative_pairs = self.builder._create_negative_pairs(
            questions, chunk_id, chunk_index, all_chunks, all_chunk_ids, embeddings
        )
        
        self.assertEqual(len(negative_pairs), 1)  # 1 question * 1 negative per positive
        
        pair = negative_pairs[0]
        self.assertEqual(pair.query, "What is ML?")
        self.assertEqual(pair.label, 0)  # Negative label
        self.assertEqual(pair.chunk_id, chunk_id)
        self.assertEqual(pair.query_id, "chunk_001_q_00_neg")
        self.assertIn(pair.passage, all_chunks)
        self.assertNotEqual(pair.passage, all_chunks[chunk_index])  # Not the same chunk


class TestTripletCreation(unittest.TestCase):
    """Test cases for triplet creation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
        self.builder.num_negatives_per_positive = 1
    
    def test_create_triplets_for_chunk(self):
        """Test creating triplets for a chunk."""
        chunk = "Machine learning is AI."
        questions = ["What is ML?"]
        chunk_id = "chunk_001"
        chunk_index = 0
        all_chunks = ["chunk1", "chunk2", "chunk3"]
        all_chunk_ids = ["id1", "id2", "id3"]
        embeddings = [np.random.randn(10) for _ in all_chunks]
        
        triplets = self.builder._create_triplets_for_chunk(
            chunk, questions, chunk_id, chunk_index, all_chunks, all_chunk_ids, embeddings
        )
        
        self.assertEqual(len(triplets), 1)  # 1 question * 1 negative
        
        triplet = triplets[0]
        self.assertEqual(triplet.anchor, "What is ML?")
        self.assertEqual(triplet.positive, chunk)
        self.assertEqual(triplet.anchor_id, "chunk_001_q_00")
        self.assertEqual(triplet.positive_id, chunk_id)
        self.assertIn(triplet.negative, all_chunks)
        self.assertNotEqual(triplet.negative, chunk)  # Not the same chunk


class TestQueryPassageDatasetCreation(unittest.TestCase):
    """Test cases for query-passage dataset creation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
        self.builder.num_negatives_per_positive = 1
    
    def test_create_query_passage_dataset_basic(self):
        """Test basic query-passage dataset creation."""
        chunks = ["chunk1", "chunk2"]
        questions = [["q1"], ["q2"]]
        chunk_ids = ["id1", "id2"]
        
        result = self.builder.create_query_passage_dataset(
            chunks, questions, chunk_ids, show_progress=False
        )
        
        self.assertEqual(result.dataset_type, "query_passage")
        self.assertEqual(result.total_items, 2)  # 2 positive pairs
        self.assertEqual(result.positive_items, 2)
        self.assertEqual(result.negative_items, 0)  # No embeddings provided
        self.assertGreater(result.creation_time, 0)
    
    def test_create_query_passage_dataset_with_negatives(self):
        """Test query-passage dataset creation with negative sampling."""
        chunks = ["chunk1", "chunk2", "chunk3"]
        questions = [["q1"], ["q2"], ["q3"]]
        chunk_ids = ["id1", "id2", "id3"]
        embeddings = [np.random.randn(10) for _ in chunks]
        
        result = self.builder.create_query_passage_dataset(
            chunks, questions, chunk_ids, embeddings, show_progress=False
        )
        
        self.assertEqual(result.dataset_type, "query_passage")
        self.assertEqual(result.total_items, 6)  # 3 positive + 3 negative
        self.assertEqual(result.positive_items, 3)
        self.assertEqual(result.negative_items, 3)
    
    def test_create_query_passage_dataset_metadata(self):
        """Test query-passage dataset metadata."""
        chunks = ["chunk1"]
        questions = [["q1", "q2"]]
        chunk_ids = ["id1"]
        
        result = self.builder.create_query_passage_dataset(
            chunks, questions, chunk_ids, show_progress=False
        )
        
        self.assertEqual(result.metadata["num_chunks"], 1)
        self.assertEqual(result.metadata["total_questions"], 2)
        self.assertIn("creation_timestamp", result.metadata)


class TestTripletDatasetCreation(unittest.TestCase):
    """Test cases for triplet dataset creation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
        self.builder.num_negatives_per_positive = 1
    
    def test_create_triplet_dataset_basic(self):
        """Test basic triplet dataset creation."""
        chunks = ["chunk1", "chunk2"]
        questions = [["q1"], ["q2"]]
        chunk_ids = ["id1", "id2"]
        
        result = self.builder.create_triplet_dataset(
            chunks, questions, chunk_ids, show_progress=False
        )
        
        self.assertEqual(result.dataset_type, "triplet")
        self.assertEqual(result.total_items, 2)  # 2 triplets
        self.assertEqual(result.positive_items, 2)
        self.assertEqual(result.negative_items, 2)
    
    def test_create_triplet_dataset_with_embeddings(self):
        """Test triplet dataset creation with embeddings."""
        chunks = ["chunk1", "chunk2", "chunk3"]
        questions = [["q1"], ["q2"], ["q3"]]
        chunk_ids = ["id1", "id2", "id3"]
        embeddings = [np.random.randn(10) for _ in chunks]
        
        result = self.builder.create_triplet_dataset(
            chunks, questions, chunk_ids, embeddings, show_progress=False
        )
        
        self.assertEqual(result.dataset_type, "triplet")
        self.assertEqual(result.total_items, 3)  # 3 triplets
        self.assertEqual(result.positive_items, 3)
        self.assertEqual(result.negative_items, 3)


class TestDatasetSplitting(unittest.TestCase):
    """Test cases for dataset splitting functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder(train_split=0.7, val_split=0.3)
    
    def test_split_dataset_query_passage(self):
        """Test splitting query-passage dataset."""
        pairs = [
            QueryPassagePair("q1", "p1", 1, "c1", "q1", {}),
            QueryPassagePair("q2", "p2", 0, "c2", "q2", {}),
            QueryPassagePair("q3", "p3", 1, "c3", "q3", {}),
            QueryPassagePair("q4", "p4", 0, "c4", "q4", {}),
            QueryPassagePair("q5", "p5", 1, "c5", "q5", {})
        ]
        
        dataset_result = DatasetResult(
            dataset_type="query_passage",
            data=pairs,
            total_items=5,
            positive_items=3,
            negative_items=2,
            metadata={},
            creation_time=0.0
        )
        
        splits = self.builder.split_dataset(dataset_result)
        
        self.assertIn("train", splits)
        self.assertIn("val", splits)
        
        train_dataset = splits["train"]
        val_dataset = splits["val"]
        
        self.assertEqual(train_dataset.dataset_type, "query_passage")
        self.assertEqual(val_dataset.dataset_type, "query_passage")
        
        # Check split ratios (allowing for rounding)
        total_items = len(train_dataset.data) + len(val_dataset.data)
        self.assertEqual(total_items, 5)
        self.assertGreaterEqual(len(train_dataset.data), 3)  # At least 70%
        self.assertLessEqual(len(val_dataset.data), 2)  # At most 30%
    
    def test_split_dataset_triplet(self):
        """Test splitting triplet dataset."""
        triplets = [
            Triplet("a1", "p1", "n1", "aid1", "pid1", "nid1", {}),
            Triplet("a2", "p2", "n2", "aid2", "pid2", "nid2", {}),
            Triplet("a3", "p3", "n3", "aid3", "pid3", "nid3", {})
        ]
        
        dataset_result = DatasetResult(
            dataset_type="triplet",
            data=triplets,
            total_items=3,
            positive_items=3,
            negative_items=3,
            metadata={},
            creation_time=0.0
        )
        
        splits = self.builder.split_dataset(dataset_result)
        
        train_dataset = splits["train"]
        val_dataset = splits["val"]
        
        self.assertEqual(train_dataset.dataset_type, "triplet")
        self.assertEqual(val_dataset.dataset_type, "triplet")
    
    def test_split_dataset_invalid_ratios(self):
        """Test dataset splitting with invalid ratios."""
        pairs = [QueryPassagePair("q1", "p1", 1, "c1", "q1", {})]
        dataset_result = DatasetResult("query_passage", pairs, 1, 1, 0, {}, 0.0)
        
        with self.assertRaises(ValueError) as context:
            self.builder.split_dataset(dataset_result, train_split=0.8, val_split=0.5)
        
        self.assertIn("Train and validation splits cannot exceed 1.0", str(context.exception))


class TestDatasetValidation(unittest.TestCase):
    """Test cases for dataset validation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
    
    def test_validate_dataset_valid(self):
        """Test validation of valid dataset."""
        pairs = [
            QueryPassagePair("q1", "p1", 1, "c1", "q1", {}),
            QueryPassagePair("q2", "p2", 0, "c2", "q2", {})
        ]
        
        dataset_result = DatasetResult("query_passage", pairs, 2, 1, 1, {}, 0.0)
        
        validation = self.builder.validate_dataset(dataset_result)
        
        self.assertTrue(validation["is_valid"])
        self.assertEqual(validation["total_items"], 2)
        self.assertEqual(validation["positive_items"], 1)
        self.assertEqual(validation["negative_items"], 1)
        self.assertEqual(validation["empty_items"], 0)
        self.assertEqual(validation["duplicates"], 0)
        self.assertEqual(len(validation["validation_errors"]), 0)
    
    def test_validate_dataset_empty_items(self):
        """Test validation of dataset with empty items."""
        pairs = [
            QueryPassagePair("q1", "p1", 1, "c1", "q1", {}),
            QueryPassagePair("", "p2", 0, "c2", "q2", {}),  # Empty query
            QueryPassagePair("q3", "", 1, "c3", "q3", {})   # Empty passage
        ]
        
        dataset_result = DatasetResult("query_passage", pairs, 3, 2, 1, {}, 0.0)
        
        validation = self.builder.validate_dataset(dataset_result)
        
        self.assertFalse(validation["is_valid"])
        self.assertEqual(validation["empty_items"], 2)
        self.assertGreater(len(validation["validation_errors"]), 0)
    
    def test_validate_dataset_duplicates(self):
        """Test validation of dataset with duplicates."""
        pairs = [
            QueryPassagePair("q1", "p1", 1, "c1", "q1", {}),
            QueryPassagePair("q1", "p1", 0, "c2", "q2", {}),  # Duplicate
            QueryPassagePair("q3", "p3", 1, "c3", "q3", {})
        ]
        
        dataset_result = DatasetResult("query_passage", pairs, 3, 2, 1, {}, 0.0)
        
        validation = self.builder.validate_dataset(dataset_result)
        
        self.assertFalse(validation["is_valid"])
        self.assertEqual(validation["duplicates"], 1)
        self.assertIn("Found 1 duplicate items", validation["validation_errors"][0])
    
    def test_validate_dataset_single_label(self):
        """Test validation of dataset with only one label type."""
        pairs = [
            QueryPassagePair("q1", "p1", 1, "c1", "q1", {}),
            QueryPassagePair("q2", "p2", 1, "c2", "q2", {}),  # Same label
            QueryPassagePair("q3", "p3", 1, "c3", "q3", {})   # Same label
        ]
        
        dataset_result = DatasetResult("query_passage", pairs, 3, 3, 0, {}, 0.0)
        
        validation = self.builder.validate_dataset(dataset_result)
        
        self.assertFalse(validation["is_valid"])
        self.assertIn("Dataset has only one label type", validation["validation_errors"][0])
    
    def test_validate_dataset_triplet(self):
        """Test validation of triplet dataset."""
        triplets = [
            Triplet("a1", "p1", "n1", "aid1", "pid1", "nid1", {}),
            Triplet("a2", "p2", "n2", "aid2", "pid2", "nid2", {})
        ]
        
        dataset_result = DatasetResult("triplet", triplets, 2, 2, 2, {}, 0.0)
        
        validation = self.builder.validate_dataset(dataset_result)
        
        self.assertTrue(validation["is_valid"])
        self.assertEqual(validation["total_items"], 2)
        self.assertEqual(validation["positive_items"], 2)
        self.assertEqual(validation["negative_items"], 2)


class TestExportOperations(unittest.TestCase):
    """Test cases for export operations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
        
        # Create sample dataset
        self.sample_pairs = [
            QueryPassagePair("q1", "p1", 1, "c1", "q1", {"test": "data"}),
            QueryPassagePair("q2", "p2", 0, "c2", "q2", {"test": "data"})
        ]
        
        self.sample_dataset = DatasetResult(
            dataset_type="query_passage",
            data=self.sample_pairs,
            total_items=2,
            positive_items=1,
            negative_items=1,
            metadata={"creation_timestamp": 1234567890},
            creation_time=1.5
        )
    
    def test_export_json(self):
        """Test exporting dataset as JSON."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test.json"
            
            self.builder.export_dataset(self.sample_dataset, output_path, "json")
            
            # Verify file was created
            self.assertTrue(output_path.exists())
            
            # Verify file content
            with open(output_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.assertEqual(data["dataset_type"], "query_passage")
            self.assertEqual(data["total_items"], 2)
            self.assertEqual(len(data["data"]), 2)
            self.assertEqual(data["data"][0]["query"], "q1")
            self.assertEqual(data["data"][0]["label"], 1)
    
    def test_export_csv(self):
        """Test exporting dataset as CSV."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test.csv"
            
            self.builder.export_dataset(self.sample_dataset, output_path, "csv")
            
            # Verify file was created
            self.assertTrue(output_path.exists())
            
            # Verify file content
            df = pd.read_csv(output_path)
            self.assertEqual(len(df), 2)
            self.assertIn("query", df.columns)
            self.assertIn("passage", df.columns)
            self.assertIn("label", df.columns)
            self.assertEqual(df.iloc[0]["query"], "q1")
            self.assertEqual(df.iloc[0]["label"], 1)
    
    def test_export_huggingface(self):
        """Test exporting dataset as HuggingFace dataset."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_hf"
            
            self.builder.export_dataset(self.sample_dataset, output_path, "huggingface")
            
            # Verify directory was created
            self.assertTrue(output_path.exists())
            self.assertTrue(output_path.is_dir())
            
            # Verify dataset files exist
            self.assertTrue((output_path / "dataset_info.json").exists())
            self.assertTrue((output_path / "state.json").exists())
    
    def test_export_unsupported_format(self):
        """Test exporting with unsupported format."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test.txt"
            
            with self.assertRaises(ValueError) as context:
                self.builder.export_dataset(self.sample_dataset, output_path, "txt")
            
            self.assertIn("Unsupported export format", str(context.exception))
    
    def test_export_triplet_dataset(self):
        """Test exporting triplet dataset."""
        triplets = [
            Triplet("a1", "p1", "n1", "aid1", "pid1", "nid1", {}),
            Triplet("a2", "p2", "n2", "aid2", "pid2", "nid2", {})
        ]
        
        triplet_dataset = DatasetResult(
            dataset_type="triplet",
            data=triplets,
            total_items=2,
            positive_items=2,
            negative_items=2,
            metadata={},
            creation_time=0.0
        )
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "triplets.csv"
            
            self.builder.export_dataset(triplet_dataset, output_path, "csv")
            
            # Verify file content
            df = pd.read_csv(output_path)
            self.assertEqual(len(df), 2)
            self.assertIn("anchor", df.columns)
            self.assertIn("positive", df.columns)
            self.assertIn("negative", df.columns)
            self.assertEqual(df.iloc[0]["anchor"], "a1")


class TestUtilityMethods(unittest.TestCase):
    """Test cases for utility methods."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
    
    def test_is_positive_item_query_passage(self):
        """Test _is_positive_item with QueryPassagePair."""
        positive_pair = QueryPassagePair("q1", "p1", 1, "c1", "q1", {})
        negative_pair = QueryPassagePair("q2", "p2", 0, "c2", "q2", {})
        
        self.assertTrue(self.builder._is_positive_item(positive_pair))
        self.assertFalse(self.builder._is_positive_item(negative_pair))
    
    def test_is_positive_item_triplet(self):
        """Test _is_positive_item with Triplet."""
        triplet = Triplet("a1", "p1", "n1", "aid1", "pid1", "nid1", {})
        
        self.assertTrue(self.builder._is_positive_item(triplet))


class TestIntegration(unittest.TestCase):
    """Integration tests for the dataset builder."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = DatasetBuilder()
        self.builder.num_negatives_per_positive = 1
    
    def test_full_workflow_query_passage(self):
        """Test complete workflow for query-passage dataset creation."""
        # Sample data
        chunks = ["chunk1", "chunk2", "chunk3"]
        questions = [["q1"], ["q2"], ["q3"]]
        chunk_ids = ["id1", "id2", "id3"]
        embeddings = [np.random.randn(10) for _ in chunks]
        
        # Create dataset
        result = self.builder.create_query_passage_dataset(
            chunks, questions, chunk_ids, embeddings, show_progress=False
        )
        
        # Split dataset
        splits = self.builder.split_dataset(result)
        
        # Validate datasets
        main_validation = self.builder.validate_dataset(result)
        train_validation = self.builder.validate_dataset(splits["train"])
        val_validation = self.builder.validate_dataset(splits["val"])
        
        # Export datasets
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            
            self.builder.export_dataset(result, output_dir / "main.json", "json")
            self.builder.export_dataset(splits["train"], output_dir / "train.json", "json")
            self.builder.export_dataset(splits["val"], output_dir / "val.json", "json")
            
            # Verify files were created
            self.assertTrue((output_dir / "main.json").exists())
            self.assertTrue((output_dir / "train.json").exists())
            self.assertTrue((output_dir / "val.json").exists())
        
        # Verify results
        self.assertEqual(result.dataset_type, "query_passage")
        self.assertGreater(result.total_items, 0)
        self.assertTrue(main_validation["is_valid"])
        self.assertTrue(train_validation["is_valid"])
        self.assertTrue(val_validation["is_valid"])
    
    def test_full_workflow_triplet(self):
        """Test complete workflow for triplet dataset creation."""
        # Sample data
        chunks = ["chunk1", "chunk2", "chunk3"]
        questions = [["q1"], ["q2"], ["q3"]]
        chunk_ids = ["id1", "id2", "id3"]
        embeddings = [np.random.randn(10) for _ in chunks]
        
        # Create dataset
        result = self.builder.create_triplet_dataset(
            chunks, questions, chunk_ids, embeddings, show_progress=False
        )
        
        # Split dataset
        splits = self.builder.split_dataset(result)
        
        # Validate datasets
        main_validation = self.builder.validate_dataset(result)
        
        # Export dataset
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "triplets.json"
            self.builder.export_dataset(result, output_path, "json")
            self.assertTrue(output_path.exists())
        
        # Verify results
        self.assertEqual(result.dataset_type, "triplet")
        self.assertGreater(result.total_items, 0)
        self.assertTrue(main_validation["is_valid"])
    
    def test_error_handling_robustness(self):
        """Test error handling with various edge cases."""
        # Test with empty inputs
        with self.assertRaises(ValueError):
            self.builder.create_query_passage_dataset([], [], [])
        
        # Test with mismatched lengths
        with self.assertRaises(ValueError):
            self.builder.create_query_passage_dataset(["chunk1"], [["q1"], ["q2"]], ["id1"])
        
        # Test with invalid split ratios
        pairs = [QueryPassagePair("q1", "p1", 1, "c1", "q1", {})]
        dataset_result = DatasetResult("query_passage", pairs, 1, 1, 0, {}, 0.0)
        
        with self.assertRaises(ValueError):
            self.builder.split_dataset(dataset_result, train_split=0.8, val_split=0.5)


# Pytest fixtures for more advanced testing
@pytest.fixture
def sample_dataset_builder():
    """Fixture providing a sample DatasetBuilder instance."""
    return DatasetBuilder()


@pytest.fixture
def sample_query_passage_pair():
    """Fixture providing a sample QueryPassagePair instance."""
    return QueryPassagePair(
        query="What is machine learning?",
        passage="Machine learning is a subset of AI.",
        label=1,
        chunk_id="chunk_001",
        query_id="chunk_001_q_00",
        metadata={}
    )


@pytest.fixture
def sample_triplet():
    """Fixture providing a sample Triplet instance."""
    return Triplet(
        anchor="What is machine learning?",
        positive="Machine learning is a subset of AI.",
        negative="This is about cooking recipes.",
        anchor_id="chunk_001_q_00",
        positive_id="chunk_001",
        negative_id="chunk_002",
        metadata={}
    )


def test_builder_with_pytest(sample_dataset_builder):
    """Test DatasetBuilder using pytest."""
    assert sample_dataset_builder is not None
    assert sample_dataset_builder.train_split is not None
    assert sample_dataset_builder.val_split is not None


def test_query_passage_pair_with_pytest(sample_query_passage_pair):
    """Test QueryPassagePair using pytest."""
    assert sample_query_passage_pair.label == 1
    assert sample_query_passage_pair.query == "What is machine learning?"
    assert sample_query_passage_pair.passage == "Machine learning is a subset of AI."


def test_triplet_with_pytest(sample_triplet):
    """Test Triplet using pytest."""
    assert sample_triplet.anchor == "What is machine learning?"
    assert sample_triplet.positive == "Machine learning is a subset of AI."
    assert sample_triplet.negative == "This is about cooking recipes."


if __name__ == "__main__":
    # Run the unit tests
    unittest.main(verbosity=2)
