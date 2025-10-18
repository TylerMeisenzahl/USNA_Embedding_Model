#!/usr/bin/env python3
"""
Add embeddings to query-passage dataset for demonstration purposes.
This script will generate embeddings for both queries and passages using the GPU-accelerated Ollama model.
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
from embedding_ollama_simple import SimpleOllamaEmbeddingGenerator
from config import DEVICE, BATCH_SIZE
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_dataset(file_path):
    """Load the query-passage dataset from CSV."""
    logger.info(f"Loading dataset from {file_path}")
    df = pd.read_csv(file_path)
    logger.info(f"Loaded {len(df)} rows")
    return df

def generate_embeddings_batch(texts, embedding_generator, batch_size=BATCH_SIZE):
    """Generate embeddings for a batch of texts."""
    embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        logger.info(f"Processing batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")
        
        batch_embeddings = []
        for text in batch:
            try:
                embedding = embedding_generator.generate_embedding(text)
                if embedding:
                    batch_embeddings.append(embedding)
                else:
                    logger.warning(f"Failed to generate embedding for text: {text[:50]}...")
                    batch_embeddings.append([0.0] * 1024)  # Default zero vector
            except Exception as e:
                logger.error(f"Error generating embedding: {e}")
                batch_embeddings.append([0.0] * 1024)  # Default zero vector
        
        embeddings.extend(batch_embeddings)
    
    return embeddings

def add_embeddings_to_dataset(df, embedding_generator):
    """Add query and passage embeddings to the dataset."""
    logger.info("Generating query embeddings...")
    
    # Get unique queries to avoid duplicate embedding generation
    unique_queries = df['query'].unique()
    logger.info(f"Found {len(unique_queries)} unique queries")
    
    # Generate embeddings for unique queries
    query_embeddings = generate_embeddings_batch(unique_queries, embedding_generator)
    query_embedding_map = dict(zip(unique_queries, query_embeddings))
    
    # Add query embeddings to dataframe
    df['query_embedding'] = df['query'].map(query_embedding_map)
    
    logger.info("Generating passage embeddings...")
    
    # Get unique passages to avoid duplicate embedding generation
    unique_passages = df['passage'].unique()
    logger.info(f"Found {len(unique_passages)} unique passages")
    
    # Generate embeddings for unique passages
    passage_embeddings = generate_embeddings_batch(unique_passages, embedding_generator)
    passage_embedding_map = dict(zip(unique_passages, passage_embeddings))
    
    # Add passage embeddings to dataframe
    df['passage_embedding'] = df['passage'].map(passage_embedding_map)
    
    return df

def calculate_similarity_scores(df):
    """Calculate cosine similarity between query and passage embeddings."""
    logger.info("Calculating similarity scores...")
    
    similarities = []
    for _, row in df.iterrows():
        query_emb = np.array(row['query_embedding'])
        passage_emb = np.array(row['passage_embedding'])
        
        # Calculate cosine similarity
        dot_product = np.dot(query_emb, passage_emb)
        norm_query = np.linalg.norm(query_emb)
        norm_passage = np.linalg.norm(passage_emb)
        
        if norm_query == 0 or norm_passage == 0:
            similarity = 0.0
        else:
            similarity = dot_product / (norm_query * norm_passage)
        
        similarities.append(similarity)
    
    df['similarity_score'] = similarities
    return df

def save_enhanced_dataset(df, original_file_path):
    """Save the enhanced dataset with embeddings."""
    # Create new filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = os.path.splitext(original_file_path)[0]
    new_file_path = f"{base_name}_with_embeddings_{timestamp}.csv"
    
    # Convert embeddings to string format for CSV storage
    df_copy = df.copy()
    df_copy['query_embedding'] = df_copy['query_embedding'].apply(lambda x: json.dumps(x) if isinstance(x, list) else x)
    df_copy['passage_embedding'] = df_copy['passage_embedding'].apply(lambda x: json.dumps(x) if isinstance(x, list) else x)
    
    # Save to CSV
    df_copy.to_csv(new_file_path, index=False)
    logger.info(f"Enhanced dataset saved to {new_file_path}")
    
    return new_file_path

def create_demonstration_summary(df, output_file):
    """Create a summary file demonstrating the embeddings."""
    summary = {
        "dataset_info": {
            "total_rows": len(df),
            "unique_queries": df['query'].nunique(),
            "unique_passages": df['passage'].nunique(),
            "positive_pairs": len(df[df['label'] == 1]),
            "negative_pairs": len(df[df['label'] == 0])
        },
        "embedding_info": {
            "embedding_dimension": len(df['query_embedding'].iloc[0]) if len(df) > 0 else 0,
            "model_used": "snowflake-arctic-embed2:latest",
            "device": DEVICE,
            "batch_size": BATCH_SIZE
        },
        "similarity_statistics": {
            "mean_similarity": df['similarity_score'].mean(),
            "std_similarity": df['similarity_score'].std(),
            "min_similarity": df['similarity_score'].min(),
            "max_similarity": df['similarity_score'].max(),
            "positive_mean_similarity": df[df['label'] == 1]['similarity_score'].mean(),
            "negative_mean_similarity": df[df['label'] == 0]['similarity_score'].mean()
        },
        "top_similar_pairs": df.nlargest(5, 'similarity_score')[['query', 'passage', 'label', 'similarity_score']].to_dict('records'),
        "least_similar_pairs": df.nsmallest(5, 'similarity_score')[['query', 'passage', 'label', 'similarity_score']].to_dict('records')
    }
    
    # Save summary
    summary_file = output_file.replace('.csv', '_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Demonstration summary saved to {summary_file}")
    return summary_file

def main():
    """Main function to add embeddings to the dataset."""
    print("Adding Embeddings to Query-Passage Dataset")
    print("=" * 60)
    
    # Initialize embedding generator
    logger.info("Initializing embedding generator...")
    embedding_generator = SimpleOllamaEmbeddingGenerator()
    
    # Find the most recent dataset file
    dataset_files = [f for f in os.listdir('.') if f.startswith('query_passage_dataset') and f.endswith('.csv')]
    if not dataset_files:
        logger.error("No query_passage_dataset CSV files found!")
        return
    
    # Use the most recent file
    latest_file = max(dataset_files, key=os.path.getctime)
    logger.info(f"Using dataset file: {latest_file}")
    
    # Load dataset
    df = load_dataset(latest_file)
    
    # Add embeddings
    df_with_embeddings = add_embeddings_to_dataset(df, embedding_generator)
    
    # Calculate similarity scores
    df_with_similarities = calculate_similarity_scores(df_with_embeddings)
    
    # Save enhanced dataset
    output_file = save_enhanced_dataset(df_with_similarities, latest_file)
    
    # Create demonstration summary
    summary_file = create_demonstration_summary(df_with_similarities, output_file)
    
    print(f"\nSUCCESS: Embeddings successfully added to dataset!")
    print(f"Enhanced dataset: {output_file}")
    print(f"Summary file: {summary_file}")
    print(f"Ready for embedding demonstrations!")

if __name__ == "__main__":
    main()
