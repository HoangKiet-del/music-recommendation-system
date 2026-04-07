#!/usr/bin/env python3
"""
Generate synthetic music dataset for recommendation system.
Creates users, songs, and rating data for collaborative filtering.
"""

import json
import os
import random
from pathlib import Path

def generate_synthetic_data():
    """Generate synthetic users, songs, and ratings."""
    
    # Configuration
    NUM_USERS = 150
    NUM_SONGS = 700
    SPARSITY = 0.15  # 15% of possible ratings
    
    print(f"Generating synthetic dataset...")
    print(f"  Users: {NUM_USERS}")
    print(f"  Songs: {NUM_SONGS}")
    print(f"  Sparsity: {SPARSITY * 100}%")
    
    # Generate songs
    genres = ["Pop", "Rock", "Hip-Hop", "Jazz", "Classical", "Electronic", "Country", "R&B"]
    artists = [f"Artist_{i}" for i in range(1, 101)]
    
    songs = []
    for i in range(NUM_SONGS):
        songs.append({
            "id": i,
            "title": f"Song {i}",
            "artist": random.choice(artists),
            "genre": random.choice(genres),
            "year": random.randint(2000, 2024)
        })
    
    # Generate users
    users = []
    for i in range(NUM_USERS):
        users.append({
            "id": i,
            "username": f"user_{i}",
            "email": f"user{i}@example.com"
        })
    
    # Generate ratings (sparse matrix)
    ratings = []
    num_ratings = int(NUM_USERS * NUM_SONGS * SPARSITY)
    rating_set = set()
    
    while len(ratings) < num_ratings:
        user_id = random.randint(0, NUM_USERS - 1)
        song_id = random.randint(0, NUM_SONGS - 1)
        
        if (user_id, song_id) not in rating_set:
            rating_set.add((user_id, song_id))
            ratings.append({
                "user_id": user_id,
                "song_id": song_id,
                "rating": random.randint(1, 5)
            })
    
    # Create data directory
    data_dir = Path("/vercel/share/v0-project/public/data")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Save data as JSON
    with open(data_dir / "users.json", "w") as f:
        json.dump(users, f, indent=2)
    
    with open(data_dir / "songs.json", "w") as f:
        json.dump(songs, f, indent=2)
    
    with open(data_dir / "ratings.json", "w") as f:
        json.dump(ratings, f, indent=2)
    
    print(f"\n✓ Data generated successfully!")
    print(f"  Ratings created: {len(ratings)}")
    print(f"  Data saved to: {data_dir}")
    
    return users, songs, ratings

if __name__ == "__main__":
    generate_synthetic_data()
