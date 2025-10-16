"""
Simple Dataset Builder - Educational Version for Undergraduate Learning

This module demonstrates how to create training datasets from processed text and questions.
It's designed to be easy to understand for students learning about:
- Dataset creation for AI training
- Query-passage pairs and triplet learning
- Data structures and organization
- Python programming concepts

Key Concepts Covered:
1. Dataset Building: Creating training data for AI models
2. Query-Passage Pairs: Matching questions with relevant text passages
3. Triplet Learning: Using anchor-positive-negative examples
4. Data Organization: Structuring data for machine learning
5. Error Handling: Dealing with missing or invalid data

Author: Educational Module for USNA Embedding Model Project
"""

import pandas as pd  # For working with tabular data
import json         # For saving datasets in JSON format
import logging      # For recording what the program is doing
from pathlib import Path  # For handling file paths
from typing import List, Dict, Any, Optional  # Type hints for better code documentation
from datetime import datetime  # For timestamping datasets

# Configure logging - set up how we want to record program activity
logging.basicConfig(
    level=logging.INFO,  # Show INFO level messages and above
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SimpleDatasetBuilder:
    """
    A simple dataset builder designed for educational purposes.
    
    This class demonstrates how to create training datasets for AI models.
    It can create two types of datasets:
    1. Query-Passage Pairs: For training models to match questions with relevant text
    2. Triplets: For training models to understand similarity relationships
    
    The class is designed to be easy to understand and modify for learning purposes.
    """
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize the dataset builder.
        
        Args:
            output_dir: Directory to save datasets (optional)
        """
        self.output_dir = output_dir or Path("data/processed")
        self.output_dir.mkdir(parents=True, exist_ok=True)  # Create directory if it doesn't exist
        logger.info(f"SimpleDatasetBuilder initialized. Output directory: {self.output_dir}")
    
    def create_query_passage_pairs(self, 
                                 chunks: List[str], 
                                 questions: List[List[str]], 
                                 chunk_ids: List[str],
                                 embeddings: Optional[List[List[float]]] = None,
                                 show_progress: bool = True) -> Dict[str, Any]:
        """
        Create query-passage pairs from chunks and questions.
        
        This method creates positive pairs (question matches its source chunk) and
        negative pairs (question with different chunks) for training.
        
        Args:
            chunks: List of text chunks
            questions: List of question lists (one list per chunk)
            chunk_ids: List of unique identifiers for chunks
            embeddings: Optional list of embeddings for each chunk
            show_progress: Whether to show progress messages
            
        Returns:
            Dictionary containing the dataset and metadata
        """
        if show_progress:
            print("🔧 Creating Query-Passage Pairs Dataset...")
        
        pairs = []
        total_questions = sum(len(q_list) for q_list in questions)
        processed_questions = 0
        
        # Create positive pairs (question matches its source chunk)
        for i, (chunk, question_list, chunk_id) in enumerate(zip(chunks, questions, chunk_ids)):
            for j, question in enumerate(question_list):
                # Positive pair: question with its source chunk
                pairs.append({
                    'query': question,
                    'passage': chunk,
                    'label': 1,  # 1 means this is a positive match
                    'chunk_id': chunk_id,
                    'query_id': f"{chunk_id}_q_{j:02d}",
                    'metadata': {
                        'chunk_index': i,
                        'question_index': j,
                        'pair_type': 'positive',
                        'chunk_length': len(chunk),
                        'question_length': len(question)
                    }
                })
                
                # Create negative pairs (question with different chunks)
                # We create a few negative examples for each question
                negative_count = 0
                max_negatives = min(3, len(chunks) - 1)  # Limit negative examples
                
                for k, other_chunk in enumerate(chunks):
                    if k != i and negative_count < max_negatives:  # Don't pair with the same chunk
                        pairs.append({
                            'query': question,
                            'passage': other_chunk,
                            'label': 0,  # 0 means this is a negative match
                            'chunk_id': chunk_id,
                            'query_id': f"{chunk_id}_q_{j:02d}_neg_{negative_count}",
                            'metadata': {
                                'chunk_index': i,
                                'question_index': j,
                                'negative_chunk_index': k,
                                'negative_chunk_id': chunk_ids[k],
                                'pair_type': 'negative',
                                'chunk_length': len(other_chunk),
                                'question_length': len(question)
                            }
                        })
                        negative_count += 1
                
                processed_questions += 1
                if show_progress and processed_questions % 10 == 0:
                    print(f"   Processed {processed_questions}/{total_questions} questions...")
        
        # Create result dictionary
        result = {
            'dataset_type': 'query_passage',
            'creation_time': datetime.now().isoformat(),
            'total_pairs': len(pairs),
            'positive_pairs': len([p for p in pairs if p['label'] == 1]),
            'negative_pairs': len([p for p in pairs if p['label'] == 0]),
            'chunks_used': len(chunks),
            'total_questions': total_questions,
            'data': pairs
        }
        
        if show_progress:
            print(f"✅ Created {len(pairs)} query-passage pairs")
            print(f"   - Positive pairs: {result['positive_pairs']}")
            print(f"   - Negative pairs: {result['negative_pairs']}")
        
        return result
    
    def create_triplets(self, 
                       chunks: List[str], 
                       questions: List[List[str]], 
                       chunk_ids: List[str],
                       embeddings: Optional[List[List[float]]] = None,
                       show_progress: bool = True) -> Dict[str, Any]:
        """
        Create triplets (anchor, positive, negative) from chunks and questions.
        
        This method creates triplets for triplet learning, where:
        - Anchor: The question
        - Positive: The correct answer (source chunk)
        - Negative: An incorrect answer (different chunk)
        
        Args:
            chunks: List of text chunks
            questions: List of question lists (one list per chunk)
            chunk_ids: List of unique identifiers for chunks
            embeddings: Optional list of embeddings for each chunk
            show_progress: Whether to show progress messages
            
        Returns:
            Dictionary containing the dataset and metadata
        """
        if show_progress:
            print("🔧 Creating Triplet Dataset...")
        
        triplets = []
        total_questions = sum(len(q_list) for q_list in questions)
        processed_questions = 0
        
        for i, (chunk, question_list, chunk_id) in enumerate(zip(chunks, questions, chunk_ids)):
            for j, question in enumerate(question_list):
                # Find a different chunk for the negative example
                for k, other_chunk in enumerate(chunks):
                    if k != i:  # Don't use the same chunk
                        triplets.append({
                            'anchor': question,  # The question
                            'positive': chunk,   # The correct answer
                            'negative': other_chunk,  # An incorrect answer
                            'chunk_id': chunk_id,
                            'triplet_id': f"{chunk_id}_t_{j:02d}_{k:02d}",
                            'metadata': {
                                'chunk_index': i,
                                'question_index': j,
                                'negative_chunk_index': k,
                                'negative_chunk_id': chunk_ids[k],
                                'anchor_length': len(question),
                                'positive_length': len(chunk),
                                'negative_length': len(other_chunk)
                            }
                        })
                        break  # Only create one negative example per question
                
                processed_questions += 1
                if show_progress and processed_questions % 10 == 0:
                    print(f"   Processed {processed_questions}/{total_questions} questions...")
        
        # Create result dictionary
        result = {
            'dataset_type': 'triplet',
            'creation_time': datetime.now().isoformat(),
            'total_triplets': len(triplets),
            'chunks_used': len(chunks),
            'total_questions': total_questions,
            'data': triplets
        }
        
        if show_progress:
            print(f"✅ Created {len(triplets)} triplets")
        
        return result
    
    def save_dataset(self, dataset: Dict[str, Any], filename: str) -> Path:
        """
        Save a dataset to a JSON file.
        
        Args:
            dataset: The dataset dictionary to save
            filename: Name of the file (without extension)
            
        Returns:
            Path to the saved file
        """
        output_path = self.output_dir / f"{filename}.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Dataset saved to: {output_path}")
        return output_path
    
    def load_dataset(self, filename: str) -> Dict[str, Any]:
        """
        Load a dataset from a JSON file.
        
        Args:
            filename: Name of the file (without extension)
            
        Returns:
            The loaded dataset dictionary
        """
        input_path = self.output_dir / f"{filename}.json"
        
        with open(input_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        logger.info(f"Dataset loaded from: {input_path}")
        return dataset
    
    def create_pandas_dataframe(self, dataset: Dict[str, Any]) -> pd.DataFrame:
        """
        Convert a dataset to a pandas DataFrame for analysis.
        
        Args:
            dataset: The dataset dictionary
            
        Returns:
            A pandas DataFrame containing the dataset
        """
        if dataset['dataset_type'] == 'query_passage':
            # Flatten the data for DataFrame creation
            rows = []
            for item in dataset['data']:
                row = {
                    'query': item['query'],
                    'passage': item['passage'],
                    'label': item['label'],
                    'chunk_id': item['chunk_id'],
                    'query_id': item['query_id']
                }
                # Add metadata as separate columns
                for key, value in item['metadata'].items():
                    row[f'meta_{key}'] = value
                rows.append(row)
            
            return pd.DataFrame(rows)
        
        elif dataset['dataset_type'] == 'triplet':
            # Flatten the data for DataFrame creation
            rows = []
            for item in dataset['data']:
                row = {
                    'anchor': item['anchor'],
                    'positive': item['positive'],
                    'negative': item['negative'],
                    'chunk_id': item['chunk_id'],
                    'triplet_id': item['triplet_id']
                }
                # Add metadata as separate columns
                for key, value in item['metadata'].items():
                    row[f'meta_{key}'] = value
                rows.append(row)
            
            return pd.DataFrame(rows)
        
        else:
            raise ValueError(f"Unknown dataset type: {dataset['dataset_type']}")
    
    def get_dataset_summary(self, dataset: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get a summary of the dataset statistics.
        
        Args:
            dataset: The dataset dictionary
            
        Returns:
            Dictionary containing summary statistics
        """
        summary = {
            'dataset_type': dataset['dataset_type'],
            'creation_time': dataset['creation_time'],
            'total_items': len(dataset['data']),
            'chunks_used': dataset.get('chunks_used', 0),
            'total_questions': dataset.get('total_questions', 0)
        }
        
        if dataset['dataset_type'] == 'query_passage':
            summary.update({
                'positive_pairs': dataset.get('positive_pairs', 0),
                'negative_pairs': dataset.get('negative_pairs', 0),
                'positive_ratio': dataset.get('positive_pairs', 0) / len(dataset['data']) if dataset['data'] else 0
            })
        
        return summary


# Example usage and testing
if __name__ == "__main__":
    """
    Test the SimpleDatasetBuilder with sample data.
    This section demonstrates how to use the class.
    """
    print("🧪 Testing SimpleDatasetBuilder...")
    print("=" * 50)
    
    # Create sample data for testing
    sample_chunks = [
        "Linear programming is a mathematical method for finding the best outcome in a mathematical model.",
        "Integer programming is an extension of linear programming where some variables must be integers.",
        "The simplex method is an algorithm for solving linear programming problems."
    ]
    
    sample_questions = [
        ["What is linear programming?", "How does linear programming work?"],
        ["What is integer programming?", "What are the constraints in integer programming?"],
        ["What is the simplex method?", "How does the simplex method solve problems?"]
    ]
    
    sample_chunk_ids = ["chunk_001", "chunk_002", "chunk_003"]
    
    # Initialize the dataset builder
    builder = SimpleDatasetBuilder()
    
    # Create query-passage pairs
    print("\n🔧 Creating Query-Passage Pairs...")
    query_passage_dataset = builder.create_query_passage_pairs(
        chunks=sample_chunks,
        questions=sample_questions,
        chunk_ids=sample_chunk_ids,
        show_progress=True
    )
    
    # Create triplets
    print("\n🔧 Creating Triplets...")
    triplet_dataset = builder.create_triplets(
        chunks=sample_chunks,
        questions=sample_questions,
        chunk_ids=sample_chunk_ids,
        show_progress=True
    )
    
    # Show summaries
    print("\n📊 Dataset Summaries:")
    print("Query-Passage Pairs:")
    summary = builder.get_dataset_summary(query_passage_dataset)
    for key, value in summary.items():
        print(f"   {key}: {value}")
    
    print("\nTriplets:")
    summary = builder.get_dataset_summary(triplet_dataset)
    for key, value in summary.items():
        print(f"   {key}: {value}")
    
    # Convert to pandas DataFrames
    print("\n📋 Converting to Pandas DataFrames...")
    query_passage_df = builder.create_pandas_dataframe(query_passage_dataset)
    triplet_df = builder.create_pandas_dataframe(triplet_dataset)
    
    print(f"Query-Passage DataFrame shape: {query_passage_df.shape}")
    print(f"Triplet DataFrame shape: {triplet_df.shape}")
    
    # Show sample data
    print("\n📝 Sample Query-Passage Pairs:")
    print(query_passage_df.head(3).to_string())
    
    print("\n📝 Sample Triplets:")
    print(triplet_df.head(3).to_string())
    
    print("\n✅ SimpleDatasetBuilder test completed successfully!")
