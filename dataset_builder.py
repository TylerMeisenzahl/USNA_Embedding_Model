"""
Dataset Builder Module for EmbeddingGemma Pipeline

This module handles the creation of fine-tuning datasets from chunks, embeddings,
and generated questions. It supports both query-passage pairs and triplet formats
suitable for different fine-tuning approaches.

Key Features:
- Query-passage pair dataset creation
- Triplet dataset creation (anchor, positive, negative)
- Negative sampling strategies
- Dataset splitting and validation
- Multiple output formats (JSON, CSV, HuggingFace datasets)
- Quality validation and filtering

Author: AI Assistant
Date: 2024
"""

import os
import json
import logging
import random
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple, Set
from dataclasses import dataclass, asdict
from collections import defaultdict
import hashlib

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from datasets import Dataset, DatasetDict
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from config import (
    DATASET_CONFIG,
    NEGATIVE_SAMPLING,
    PROCESSED_DATA_DIR,
    VALIDATION_CONFIG,
    OUTPUT_PATTERNS
)

# Set up logging
logger = logging.getLogger(__name__)

# Set up rich console for better output formatting
console = Console()


@dataclass
class QueryPassagePair:
    """
    A query-passage pair for fine-tuning.
    
    Attributes:
        query (str): The query/question
        passage (str): The relevant passage/chunk
        label (int): Relevance label (1 for relevant, 0 for irrelevant)
        chunk_id (str): Identifier for the source chunk
        query_id (str): Identifier for the query
        metadata (Dict[str, Any]): Additional metadata
    """
    query: str
    passage: str
    label: int
    chunk_id: str
    query_id: str
    metadata: Dict[str, Any]


@dataclass
class Triplet:
    """
    A triplet for contrastive learning (anchor, positive, negative).
    
    Attributes:
        anchor (str): The anchor query
        positive (str): The positive (relevant) passage
        negative (str): The negative (irrelevant) passage
        anchor_id (str): Identifier for the anchor
        positive_id (str): Identifier for the positive passage
        negative_id (str): Identifier for the negative passage
        metadata (Dict[str, Any]): Additional metadata
    """
    anchor: str
    positive: str
    negative: str
    anchor_id: str
    positive_id: str
    negative_id: str
    metadata: Dict[str, Any]


@dataclass
class DatasetResult:
    """
    Result of dataset building containing the created dataset and metadata.
    
    Attributes:
        dataset_type (str): Type of dataset ("query_passage" or "triplet")
        data (List[Union[QueryPassagePair, Triplet]]): The dataset items
        total_items (int): Total number of items in the dataset
        positive_items (int): Number of positive/relevant items
        negative_items (int): Number of negative/irrelevant items
        metadata (Dict[str, Any]): Dataset metadata
        creation_time (float): Time taken to create the dataset
    """
    dataset_type: str
    data: List[Union[QueryPassagePair, Triplet]]
    total_items: int
    positive_items: int
    negative_items: int
    metadata: Dict[str, Any]
    creation_time: float


class DatasetBuilder:
    """
    A comprehensive dataset builder that creates fine-tuning datasets from
    chunks, embeddings, and generated questions.
    
    This class provides methods to:
    1. Create query-passage pair datasets
    2. Create triplet datasets for contrastive learning
    3. Implement various negative sampling strategies
    4. Split datasets into train/validation sets
    5. Export datasets in multiple formats
    6. Validate dataset quality
    """
    
    def __init__(
        self,
        train_split: float = None,
        val_split: float = None,
        random_seed: int = None,
        shuffle: bool = None
    ):
        """
        Initialize the dataset builder.
        
        Args:
            train_split (float, optional): Fraction of data for training.
                Defaults to value from config.
            val_split (float, optional): Fraction of data for validation.
                Defaults to value from config.
            random_seed (int, optional): Random seed for reproducibility.
                Defaults to value from config.
            shuffle (bool, optional): Whether to shuffle data before splitting.
                Defaults to value from config.
        """
        self.train_split = train_split or DATASET_CONFIG["train_split"]
        self.val_split = val_split or DATASET_CONFIG["val_split"]
        self.random_seed = random_seed or DATASET_CONFIG["random_seed"]
        self.shuffle = shuffle or DATASET_CONFIG["shuffle"]
        
        # Negative sampling configuration
        self.num_negatives_per_positive = NEGATIVE_SAMPLING["num_negatives_per_positive"]
        self.hard_negative_mining = NEGATIVE_SAMPLING["hard_negative_mining"]
        self.negative_sampling_strategy = NEGATIVE_SAMPLING["negative_sampling_strategy"]
        
        # Set random seed
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        
        logger.info(f"Initialized DatasetBuilder with train_split={self.train_split}, val_split={self.val_split}")
    
    def create_query_passage_dataset(
        self,
        chunks: List[str],
        questions: List[List[str]],
        chunk_ids: List[str],
        embeddings: Optional[List[np.ndarray]] = None,
        show_progress: bool = True
    ) -> DatasetResult:
        """
        Create a query-passage pair dataset.
        
        Args:
            chunks (List[str]): List of text chunks
            questions (List[List[str]]): List of questions for each chunk
            chunk_ids (List[str]): List of chunk identifiers
            embeddings (Optional[List[np.ndarray]]): Embeddings for negative sampling
            show_progress (bool): Whether to show progress bar
            
        Returns:
            DatasetResult: Created query-passage dataset
        """
        import time
        start_time = time.time()
        
        logger.info(f"Creating query-passage dataset from {len(chunks)} chunks")
        
        # Validate inputs
        self._validate_inputs(chunks, questions, chunk_ids, embeddings)
        
        query_passage_pairs = []
        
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
                task = progress.add_task("Creating query-passage pairs...", total=len(chunks))
                
                for i, (chunk, chunk_questions, chunk_id) in enumerate(zip(chunks, questions, chunk_ids)):
                    pairs = self._create_positive_pairs(chunk, chunk_questions, chunk_id, i)
                    query_passage_pairs.extend(pairs)
                    
                    # Add negative pairs if embeddings are available
                    if embeddings:
                        negative_pairs = self._create_negative_pairs(
                            chunk_questions, chunk_id, i, chunks, chunk_ids, embeddings
                        )
                        query_passage_pairs.extend(negative_pairs)
                    
                    progress.update(task, advance=1)
        else:
            for i, (chunk, chunk_questions, chunk_id) in enumerate(zip(chunks, questions, chunk_ids)):
                pairs = self._create_positive_pairs(chunk, chunk_questions, chunk_id, i)
                query_passage_pairs.extend(pairs)
                
                # Add negative pairs if embeddings are available
                if embeddings:
                    negative_pairs = self._create_negative_pairs(
                        chunk_questions, chunk_id, i, chunks, chunk_ids, embeddings
                    )
                    query_passage_pairs.extend(negative_pairs)
        
        # Calculate statistics
        positive_items = sum(1 for pair in query_passage_pairs if pair.label == 1)
        negative_items = sum(1 for pair in query_passage_pairs if pair.label == 0)
        creation_time = time.time() - start_time
        
        logger.info(f"Created {len(query_passage_pairs)} query-passage pairs in {creation_time:.2f}s")
        
        return DatasetResult(
            dataset_type="query_passage",
            data=query_passage_pairs,
            total_items=len(query_passage_pairs),
            positive_items=positive_items,
            negative_items=negative_items,
            metadata={
                "num_chunks": len(chunks),
                "total_questions": sum(len(q) for q in questions),
                "negative_sampling_strategy": self.negative_sampling_strategy,
                "num_negatives_per_positive": self.num_negatives_per_positive,
                "creation_timestamp": time.time()
            },
            creation_time=creation_time
        )
    
    def create_triplet_dataset(
        self,
        chunks: List[str],
        questions: List[List[str]],
        chunk_ids: List[str],
        embeddings: Optional[List[np.ndarray]] = None,
        show_progress: bool = True
    ) -> DatasetResult:
        """
        Create a triplet dataset for contrastive learning.
        
        Args:
            chunks (List[str]): List of text chunks
            questions (List[List[str]]): List of questions for each chunk
            chunk_ids (List[str]): List of chunk identifiers
            embeddings (Optional[List[np.ndarray]]): Embeddings for negative sampling
            show_progress (bool): Whether to show progress bar
            
        Returns:
            DatasetResult: Created triplet dataset
        """
        import time
        start_time = time.time()
        
        logger.info(f"Creating triplet dataset from {len(chunks)} chunks")
        
        # Validate inputs
        self._validate_inputs(chunks, questions, chunk_ids, embeddings)
        
        triplets = []
        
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
                task = progress.add_task("Creating triplets...", total=len(chunks))
                
                for i, (chunk, chunk_questions, chunk_id) in enumerate(zip(chunks, questions, chunk_ids)):
                    chunk_triplets = self._create_triplets_for_chunk(
                        chunk, chunk_questions, chunk_id, i, chunks, chunk_ids, embeddings
                    )
                    triplets.extend(chunk_triplets)
                    
                    progress.update(task, advance=1)
        else:
            for i, (chunk, chunk_questions, chunk_id) in enumerate(zip(chunks, questions, chunk_ids)):
                chunk_triplets = self._create_triplets_for_chunk(
                    chunk, chunk_questions, chunk_id, i, chunks, chunk_ids, embeddings
                )
                triplets.extend(chunk_triplets)
        
        # Calculate statistics
        creation_time = time.time() - start_time
        
        logger.info(f"Created {len(triplets)} triplets in {creation_time:.2f}s")
        
        return DatasetResult(
            dataset_type="triplet",
            data=triplets,
            total_items=len(triplets),
            positive_items=len(triplets),  # All triplets have positive pairs
            negative_items=len(triplets),  # All triplets have negative pairs
            metadata={
                "num_chunks": len(chunks),
                "total_questions": sum(len(q) for q in questions),
                "negative_sampling_strategy": self.negative_sampling_strategy,
                "num_negatives_per_positive": self.num_negatives_per_positive,
                "creation_timestamp": time.time()
            },
            creation_time=creation_time
        )
    
    def _validate_inputs(
        self,
        chunks: List[str],
        questions: List[List[str]],
        chunk_ids: List[str],
        embeddings: Optional[List[np.ndarray]] = None
    ) -> None:
        """
        Validate input data for dataset creation.
        
        Args:
            chunks (List[str]): List of text chunks
            questions (List[List[str]]): List of questions for each chunk
            chunk_ids (List[str]): List of chunk identifiers
            embeddings (Optional[List[np.ndarray]]): Embeddings for negative sampling
            
        Raises:
            ValueError: If inputs are invalid
        """
        if not chunks:
            raise ValueError("Chunks list cannot be empty")
        
        if len(chunks) != len(questions):
            raise ValueError("Chunks and questions lists must have the same length")
        
        if len(chunks) != len(chunk_ids):
            raise ValueError("Chunks and chunk_ids lists must have the same length")
        
        if embeddings and len(embeddings) != len(chunks):
            raise ValueError("Embeddings list must have the same length as chunks")
        
        # Validate individual items
        for i, (chunk, chunk_questions, chunk_id) in enumerate(zip(chunks, questions, chunk_ids)):
            if not isinstance(chunk, str) or not chunk.strip():
                raise ValueError(f"Chunk at index {i} must be a non-empty string")
            
            if not isinstance(chunk_questions, list):
                raise ValueError(f"Questions at index {i} must be a list")
            
            if not chunk_questions:
                raise ValueError(f"Questions at index {i} cannot be empty")
            
            for j, question in enumerate(chunk_questions):
                if not isinstance(question, str) or not question.strip():
                    raise ValueError(f"Question at index {i},{j} must be a non-empty string")
    
    def _create_positive_pairs(
        self,
        chunk: str,
        questions: List[str],
        chunk_id: str,
        chunk_index: int
    ) -> List[QueryPassagePair]:
        """
        Create positive query-passage pairs for a chunk.
        
        Args:
            chunk (str): Text chunk
            questions (List[str]): Questions for the chunk
            chunk_id (str): Chunk identifier
            chunk_index (int): Index of the chunk
            
        Returns:
            List[QueryPassagePair]: Positive pairs
        """
        pairs = []
        
        for j, question in enumerate(questions):
            query_id = f"{chunk_id}_q_{j:02d}"
            
            pair = QueryPassagePair(
                query=question,
                passage=chunk,
                label=1,  # Positive pair
                chunk_id=chunk_id,
                query_id=query_id,
                metadata={
                    "chunk_index": chunk_index,
                    "question_index": j,
                    "pair_type": "positive"
                }
            )
            
            pairs.append(pair)
        
        return pairs
    
    def _create_negative_pairs(
        self,
        questions: List[str],
        chunk_id: str,
        chunk_index: int,
        all_chunks: List[str],
        all_chunk_ids: List[str],
        embeddings: List[np.ndarray]
    ) -> List[QueryPassagePair]:
        """
        Create negative query-passage pairs for a chunk.
        
        Args:
            questions (List[str]): Questions for the chunk
            chunk_id (str): Chunk identifier
            chunk_index (int): Index of the chunk
            all_chunks (List[str]): All available chunks
            all_chunk_ids (List[str]): All chunk identifiers
            embeddings (List[np.ndarray]): All embeddings
            
        Returns:
            List[QueryPassagePair]: Negative pairs
        """
        negative_pairs = []
        
        for j, question in enumerate(questions):
            # Select negative chunks based on strategy
            negative_chunk_indices = self._select_negative_chunks(
                chunk_index, all_chunks, embeddings
            )
            
            for neg_idx in negative_chunk_indices:
                if neg_idx != chunk_index:  # Ensure it's not the same chunk
                    query_id = f"{chunk_id}_q_{j:02d}_neg"
                    
                    pair = QueryPassagePair(
                        query=question,
                        passage=all_chunks[neg_idx],
                        label=0,  # Negative pair
                        chunk_id=chunk_id,
                        query_id=query_id,
                        metadata={
                            "chunk_index": chunk_index,
                            "question_index": j,
                            "negative_chunk_index": neg_idx,
                            "negative_chunk_id": all_chunk_ids[neg_idx],
                            "pair_type": "negative"
                        }
                    )
                    
                    negative_pairs.append(pair)
        
        return negative_pairs
    
    def _create_triplets_for_chunk(
        self,
        chunk: str,
        questions: List[str],
        chunk_id: str,
        chunk_index: int,
        all_chunks: List[str],
        all_chunk_ids: List[str],
        embeddings: Optional[List[np.ndarray]] = None
    ) -> List[Triplet]:
        """
        Create triplets for a chunk.
        
        Args:
            chunk (str): Text chunk
            questions (List[str]): Questions for the chunk
            chunk_id (str): Chunk identifier
            chunk_index (int): Index of the chunk
            all_chunks (List[str]): All available chunks
            all_chunk_ids (List[str]): All chunk identifiers
            embeddings (Optional[List[np.ndarray]]): All embeddings
            
        Returns:
            List[Triplet]: Triplets for the chunk
        """
        triplets = []
        
        for j, question in enumerate(questions):
            # Select negative chunks
            if embeddings:
                negative_chunk_indices = self._select_negative_chunks(
                    chunk_index, all_chunks, embeddings
                )
            else:
                # Random selection if no embeddings
                negative_chunk_indices = self._random_negative_selection(
                    chunk_index, len(all_chunks)
                )
            
            for neg_idx in negative_chunk_indices:
                if neg_idx != chunk_index:
                    anchor_id = f"{chunk_id}_q_{j:02d}"
                    positive_id = chunk_id
                    negative_id = all_chunk_ids[neg_idx]
                    
                    triplet = Triplet(
                        anchor=question,
                        positive=chunk,
                        negative=all_chunks[neg_idx],
                        anchor_id=anchor_id,
                        positive_id=positive_id,
                        negative_id=negative_id,
                        metadata={
                            "chunk_index": chunk_index,
                            "question_index": j,
                            "negative_chunk_index": neg_idx,
                            "negative_sampling_strategy": self.negative_sampling_strategy
                        }
                    )
                    
                    triplets.append(triplet)
        
        return triplets
    
    def _select_negative_chunks(
        self,
        chunk_index: int,
        all_chunks: List[str],
        embeddings: List[np.ndarray]
    ) -> List[int]:
        """
        Select negative chunks based on the sampling strategy.
        
        Args:
            chunk_index (int): Index of the current chunk
            all_chunks (List[str]): All available chunks
            embeddings (List[np.ndarray]): All embeddings
            
        Returns:
            List[int]: Indices of selected negative chunks
        """
        if self.negative_sampling_strategy == "random":
            return self._random_negative_selection(chunk_index, len(all_chunks))
        elif self.negative_sampling_strategy == "hard":
            return self._hard_negative_selection(chunk_index, embeddings)
        elif self.negative_sampling_strategy == "mixed":
            # Mix of random and hard negatives
            hard_negatives = self._hard_negative_selection(chunk_index, embeddings)
            random_negatives = self._random_negative_selection(chunk_index, len(all_chunks))
            return (hard_negatives + random_negatives)[:self.num_negatives_per_positive]
        else:
            return self._random_negative_selection(chunk_index, len(all_chunks))
    
    def _random_negative_selection(self, chunk_index: int, total_chunks: int) -> List[int]:
        """
        Randomly select negative chunks.
        
        Args:
            chunk_index (int): Index of the current chunk
            total_chunks (int): Total number of chunks
            
        Returns:
            List[int]: Indices of randomly selected negative chunks
        """
        # Create list of all indices except the current one
        available_indices = [i for i in range(total_chunks) if i != chunk_index]
        
        # Randomly sample negative indices
        num_negatives = min(self.num_negatives_per_positive, len(available_indices))
        return random.sample(available_indices, num_negatives)
    
    def _hard_negative_selection(
        self,
        chunk_index: int,
        embeddings: List[np.ndarray]
    ) -> List[int]:
        """
        Select hard negative chunks based on embedding similarity.
        
        Args:
            chunk_index (int): Index of the current chunk
            embeddings (List[np.ndarray]): All embeddings
            
        Returns:
            List[int]: Indices of hard negative chunks
        """
        if chunk_index >= len(embeddings):
            return []
        
        # Get embedding for current chunk
        current_embedding = embeddings[chunk_index].reshape(1, -1)
        
        # Calculate similarities with all other chunks
        similarities = []
        for i, embedding in enumerate(embeddings):
            if i != chunk_index:
                similarity = cosine_similarity(
                    current_embedding,
                    embedding.reshape(1, -1)
                )[0][0]
                similarities.append((i, similarity))
        
        # Sort by similarity (descending) and select top similar as hard negatives
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Select top similar chunks as hard negatives
        num_negatives = min(self.num_negatives_per_positive, len(similarities))
        return [idx for idx, _ in similarities[:num_negatives]]
    
    def split_dataset(
        self,
        dataset_result: DatasetResult,
        train_split: Optional[float] = None,
        val_split: Optional[float] = None
    ) -> Dict[str, DatasetResult]:
        """
        Split dataset into train and validation sets.
        
        Args:
            dataset_result (DatasetResult): Dataset to split
            train_split (Optional[float]): Fraction for training (overrides instance setting)
            val_split (Optional[float]): Fraction for validation (overrides instance setting)
            
        Returns:
            Dict[str, DatasetResult]: Dictionary with 'train' and 'val' datasets
        """
        train_split = train_split or self.train_split
        val_split = val_split or self.val_split
        
        if train_split + val_split > 1.0:
            raise ValueError("Train and validation splits cannot exceed 1.0")
        
        # Shuffle data if requested
        data = dataset_result.data.copy()
        if self.shuffle:
            random.shuffle(data)
        
        # Calculate split indices
        total_items = len(data)
        train_size = int(total_items * train_split)
        
        # Split data
        train_data = data[:train_size]
        val_data = data[train_size:]
        
        # Create train dataset
        train_dataset = DatasetResult(
            dataset_type=dataset_result.dataset_type,
            data=train_data,
            total_items=len(train_data),
            positive_items=sum(1 for item in train_data if self._is_positive_item(item)),
            negative_items=sum(1 for item in train_data if not self._is_positive_item(item)),
            metadata={
                **dataset_result.metadata,
                "split": "train",
                "split_ratio": train_split
            },
            creation_time=0.0
        )
        
        # Create validation dataset
        val_dataset = DatasetResult(
            dataset_type=dataset_result.dataset_type,
            data=val_data,
            total_items=len(val_data),
            positive_items=sum(1 for item in val_data if self._is_positive_item(item)),
            negative_items=sum(1 for item in val_data if not self._is_positive_item(item)),
            metadata={
                **dataset_result.metadata,
                "split": "validation",
                "split_ratio": val_split
            },
            creation_time=0.0
        )
        
        logger.info(f"Split dataset: {len(train_data)} train, {len(val_data)} validation")
        
        return {"train": train_dataset, "val": val_dataset}
    
    def _is_positive_item(self, item: Union[QueryPassagePair, Triplet]) -> bool:
        """
        Check if an item is positive (for statistics).
        
        Args:
            item (Union[QueryPassagePair, Triplet]): Dataset item
            
        Returns:
            bool: True if item is positive
        """
        if isinstance(item, QueryPassagePair):
            return item.label == 1
        elif isinstance(item, Triplet):
            return True  # All triplets are considered positive for counting
        return False
    
    def export_dataset(
        self,
        dataset_result: DatasetResult,
        output_path: Union[str, Path],
        format: str = "json"
    ) -> None:
        """
        Export dataset to file in specified format.
        
        Args:
            dataset_result (DatasetResult): Dataset to export
            output_path (Union[str, Path]): Output file path
            format (str): Export format ("json", "csv", "huggingface")
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "json":
            self._export_json(dataset_result, output_path)
        elif format == "csv":
            self._export_csv(dataset_result, output_path)
        elif format == "huggingface":
            self._export_huggingface(dataset_result, output_path)
        else:
            raise ValueError(f"Unsupported export format: {format}")
        
        logger.info(f"Exported dataset to: {output_path}")
    
    def _export_json(self, dataset_result: DatasetResult, output_path: Path) -> None:
        """Export dataset as JSON."""
        data = {
            "dataset_type": dataset_result.dataset_type,
            "total_items": dataset_result.total_items,
            "positive_items": dataset_result.positive_items,
            "negative_items": dataset_result.negative_items,
            "metadata": dataset_result.metadata,
            "creation_time": dataset_result.creation_time,
            "data": [asdict(item) for item in dataset_result.data]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def _export_csv(self, dataset_result: DatasetResult, output_path: Path) -> None:
        """Export dataset as CSV."""
        if dataset_result.dataset_type == "query_passage":
            df_data = []
            for item in dataset_result.data:
                df_data.append({
                    "query": item.query,
                    "passage": item.passage,
                    "label": item.label,
                    "chunk_id": item.chunk_id,
                    "query_id": item.query_id,
                    "metadata": json.dumps(item.metadata)
                })
        else:  # triplet
            df_data = []
            for item in dataset_result.data:
                df_data.append({
                    "anchor": item.anchor,
                    "positive": item.positive,
                    "negative": item.negative,
                    "anchor_id": item.anchor_id,
                    "positive_id": item.positive_id,
                    "negative_id": item.negative_id,
                    "metadata": json.dumps(item.metadata)
                })
        
        df = pd.DataFrame(df_data)
        df.to_csv(output_path, index=False, encoding='utf-8')
    
    def _export_huggingface(self, dataset_result: DatasetResult, output_path: Path) -> None:
        """Export dataset as HuggingFace dataset."""
        if dataset_result.dataset_type == "query_passage":
            data = {
                "query": [item.query for item in dataset_result.data],
                "passage": [item.passage for item in dataset_result.data],
                "label": [item.label for item in dataset_result.data],
                "chunk_id": [item.chunk_id for item in dataset_result.data],
                "query_id": [item.query_id for item in dataset_result.data]
            }
        else:  # triplet
            data = {
                "anchor": [item.anchor for item in dataset_result.data],
                "positive": [item.positive for item in dataset_result.data],
                "negative": [item.negative for item in dataset_result.data],
                "anchor_id": [item.anchor_id for item in dataset_result.data],
                "positive_id": [item.positive_id for item in dataset_result.data],
                "negative_id": [item.negative_id for item in dataset_result.data]
            }
        
        dataset = Dataset.from_dict(data)
        dataset.save_to_disk(str(output_path))
    
    def validate_dataset(self, dataset_result: DatasetResult) -> Dict[str, Any]:
        """
        Validate dataset quality and return validation metrics.
        
        Args:
            dataset_result (DatasetResult): Dataset to validate
            
        Returns:
            Dict[str, Any]: Validation metrics
        """
        validation_metrics = {
            "total_items": dataset_result.total_items,
            "positive_items": dataset_result.positive_items,
            "negative_items": dataset_result.negative_items,
            "positive_ratio": dataset_result.positive_items / max(dataset_result.total_items, 1),
            "negative_ratio": dataset_result.negative_items / max(dataset_result.total_items, 1),
            "validation_errors": []
        }
        
        # Check for empty items
        empty_items = 0
        for item in dataset_result.data:
            if dataset_result.dataset_type == "query_passage":
                if not item.query.strip() or not item.passage.strip():
                    empty_items += 1
            else:  # triplet
                if not item.anchor.strip() or not item.positive.strip() or not item.negative.strip():
                    empty_items += 1
        
        validation_metrics["empty_items"] = empty_items
        
        if empty_items > 0:
            validation_metrics["validation_errors"].append(f"Found {empty_items} empty items")
        
        # Check for duplicate items
        if dataset_result.dataset_type == "query_passage":
            item_hashes = set()
            duplicates = 0
            for item in dataset_result.data:
                item_hash = hashlib.md5(f"{item.query}|{item.passage}".encode()).hexdigest()
                if item_hash in item_hashes:
                    duplicates += 1
                else:
                    item_hashes.add(item_hash)
        else:  # triplet
            item_hashes = set()
            duplicates = 0
            for item in dataset_result.data:
                item_hash = hashlib.md5(f"{item.anchor}|{item.positive}|{item.negative}".encode()).hexdigest()
                if item_hash in item_hashes:
                    duplicates += 1
                else:
                    item_hashes.add(item_hash)
        
        validation_metrics["duplicates"] = duplicates
        
        if duplicates > 0:
            validation_metrics["validation_errors"].append(f"Found {duplicates} duplicate items")
        
        # Check label distribution for query-passage pairs
        if dataset_result.dataset_type == "query_passage":
            labels = [item.label for item in dataset_result.data]
            unique_labels = set(labels)
            validation_metrics["unique_labels"] = list(unique_labels)
            
            if len(unique_labels) < 2:
                validation_metrics["validation_errors"].append("Dataset has only one label type")
        
        validation_metrics["is_valid"] = len(validation_metrics["validation_errors"]) == 0
        
        return validation_metrics


def main():
    """
    Main function to demonstrate dataset building capabilities.
    This function can be used for testing and as an example of how to use the DatasetBuilder class.
    """
    console.print("📊 Dataset Builder Module - Demonstration", style="bold blue")
    
    # Initialize dataset builder
    builder = DatasetBuilder()
    
    # Sample data for demonstration
    sample_chunks = [
        "Machine learning is a subset of artificial intelligence that focuses on algorithms and statistical models.",
        "Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers.",
        "Natural language processing combines computational linguistics with machine learning to help computers understand human language.",
        "Computer vision enables machines to interpret and understand visual information from the world."
    ]
    
    sample_questions = [
        ["What is machine learning?", "How does machine learning work?", "What are the applications of machine learning?"],
        ["What is deep learning?", "How do neural networks work?", "What are the benefits of deep learning?"],
        ["What is natural language processing?", "How does NLP work?", "What are NLP applications?"],
        ["What is computer vision?", "How does computer vision work?", "What are computer vision applications?"]
    ]
    
    sample_chunk_ids = [f"chunk_{i:03d}" for i in range(len(sample_chunks))]
    
    # Sample embeddings (random for demonstration)
    sample_embeddings = [np.random.randn(768) for _ in sample_chunks]
    
    console.print(f"📝 Sample data: {len(sample_chunks)} chunks, {sum(len(q) for q in sample_questions)} questions")
    
    # Create query-passage dataset
    console.print("\n🔗 Creating query-passage dataset...")
    query_passage_result = builder.create_query_passage_dataset(
        sample_chunks, sample_questions, sample_chunk_ids, sample_embeddings
    )
    
    console.print(f"✅ Query-passage dataset created!")
    console.print(f"  - Total pairs: {query_passage_result.total_items}")
    console.print(f"  - Positive pairs: {query_passage_result.positive_items}")
    console.print(f"  - Negative pairs: {query_passage_result.negative_items}")
    console.print(f"  - Creation time: {query_passage_result.creation_time:.2f}s")
    
    # Create triplet dataset
    console.print("\n🔺 Creating triplet dataset...")
    triplet_result = builder.create_triplet_dataset(
        sample_chunks, sample_questions, sample_chunk_ids, sample_embeddings
    )
    
    console.print(f"✅ Triplet dataset created!")
    console.print(f"  - Total triplets: {triplet_result.total_items}")
    console.print(f"  - Creation time: {triplet_result.creation_time:.2f}s")
    
    # Split datasets
    console.print("\n✂️  Splitting datasets...")
    query_passage_splits = builder.split_dataset(query_passage_result)
    triplet_splits = builder.split_dataset(triplet_result)
    
    console.print(f"Query-passage splits: {len(query_passage_splits['train'].data)} train, {len(query_passage_splits['val'].data)} val")
    console.print(f"Triplet splits: {len(triplet_splits['train'].data)} train, {len(triplet_splits['val'].data)} val")
    
    # Validate datasets
    console.print("\n🔍 Validating datasets...")
    qp_validation = builder.validate_dataset(query_passage_result)
    triplet_validation = builder.validate_dataset(triplet_result)
    
    console.print(f"Query-passage validation: {'✅ Valid' if qp_validation['is_valid'] else '❌ Invalid'}")
    if qp_validation['validation_errors']:
        for error in qp_validation['validation_errors']:
            console.print(f"  - {error}")
    
    console.print(f"Triplet validation: {'✅ Valid' if triplet_validation['is_valid'] else '❌ Invalid'}")
    if triplet_validation['validation_errors']:
        for error in triplet_validation['validation_errors']:
            console.print(f"  - {error}")
    
    # Export datasets
    output_dir = PROCESSED_DATA_DIR / "datasets_demo"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    console.print(f"\n💾 Exporting datasets to: {output_dir}")
    
    # Export query-passage dataset
    builder.export_dataset(query_passage_result, output_dir / "query_passage.json", "json")
    builder.export_dataset(query_passage_result, output_dir / "query_passage.csv", "csv")
    builder.export_dataset(query_passage_result, output_dir / "query_passage_hf", "huggingface")
    
    # Export triplet dataset
    builder.export_dataset(triplet_result, output_dir / "triplets.json", "json")
    builder.export_dataset(triplet_result, output_dir / "triplets.csv", "csv")
    builder.export_dataset(triplet_result, output_dir / "triplets_hf", "huggingface")
    
    # Export splits
    builder.export_dataset(query_passage_splits['train'], output_dir / "query_passage_train.json", "json")
    builder.export_dataset(query_passage_splits['val'], output_dir / "query_passage_val.json", "json")
    builder.export_dataset(triplet_splits['train'], output_dir / "triplets_train.json", "json")
    builder.export_dataset(triplet_splits['val'], output_dir / "triplets_val.json", "json")
    
    console.print("✅ All datasets exported successfully!")


if __name__ == "__main__":
    main()
