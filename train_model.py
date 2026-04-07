#!/usr/bin/env python3
"""
Train collaborative filtering model for music recommendation.
Uses cosine similarity to find similar users and recommend songs.
"""

import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

def train_model():
    """Train collaborative filtering model."""
    
    print("Loading data...")
    data_dir = Path("/vercel/share/v0-project/public/data")
    
    with open(data_dir / "users.json") as f:
        users = json.load(f)
    
    with open(data_dir / "songs.json") as f:
        songs = json.load(f)
    
    with open(data_dir / "ratings.json") as f:
        ratings = json.load(f)
    
    num_users = len(users)
    num_songs = len(songs)
    
    print(f"  Users: {num_users}")
    print(f"  Songs: {num_songs}")
    print(f"  Ratings: {len(ratings)}")
    
    # Create user-song rating matrix
    print("\nBuilding rating matrix...")
    row = []
    col = []
    data = []
    
    for rating in ratings:
        row.append(rating["user_id"])
        col.append(rating["song_id"])
        data.append(rating["rating"])
    
    # Create sparse matrix
    rating_matrix = csr_matrix(
        (data, (row, col)),
        shape=(num_users, num_songs),
        dtype=np.float32
    )
    
    print(f"  Matrix shape: {rating_matrix.shape}")
    print(f"  Sparsity: {1 - len(ratings) / (num_users * num_songs):.2%}")
    
    # Calculate user-user similarity
    print("\nCalculating user similarity matrix...")
    user_similarity = cosine_similarity(rating_matrix, dense_output=False)
    
    # Save model data
    model_dir = Path("/vercel/share/v0-project/public/model")
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as numpy arrays for quick loading
    np.save(model_dir / "user_similarity.npy", user_similarity.toarray())
    np.save(model_dir / "rating_matrix.npy", rating_matrix.toarray())
    
    # Save metadata
    metadata = {
        "num_users": num_users,
        "num_songs": num_songs,
        "num_ratings": len(ratings),
        "model_type": "collaborative_filtering"
    }
    
    with open(model_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✓ Model trained successfully!")
    print(f"  Model saved to: {model_dir}")
    
    return rating_matrix, user_similarity

if __name__ == "__main__":
    train_model()
