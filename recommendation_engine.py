import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

class RecommendationEngine:
    def __init__(self):
        """Initialize the recommendation engine with sample movie data."""
        self.movies = self._create_movies_database()
        self.user_ratings = self._create_user_ratings_database()
        self.user_item_matrix = self._create_user_item_matrix()
        self.genre_matrix = self._create_genre_matrix()
        
    def _create_movies_database(self):
        """Create a database of movies with their genres."""
        movies_data = {
            'Movie': [
                'The Shawshank Redemption',
                'The Godfather',
                'The Dark Knight',
                'Inception',
                'Pulp Fiction',
                'Forrest Gump',
                'The Matrix',
                'Interstellar',
                'Fight Club',
                'Goodfellas',
                'The Avengers',
                'Avatar',
                'Titanic',
                'Jurassic Park',
                'The Lion King'
            ],
            'Genres': [
                'Drama, Crime',
                'Crime, Drama',
                'Action, Crime, Drama',
                'Action, Sci-Fi, Thriller',
                'Crime, Drama',
                'Drama, Romance',
                'Action, Sci-Fi',
                'Adventure, Sci-Fi, Drama',
                'Drama, Thriller',
                'Crime, Drama',
                'Action, Adventure, Sci-Fi',
                'Action, Adventure, Sci-Fi',
                'Drama, Romance',
                'Adventure, Sci-Fi',
                'Animation, Adventure, Comedy'
            ]
        }
        return pd.DataFrame(movies_data)
    
    def _create_user_ratings_database(self):
        """Create a database of user ratings for movies."""
        ratings_data = {
            'User': [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5],
            'Movie': [
                'The Shawshank Redemption', 'The Godfather', 'The Dark Knight', 'Inception',
                'Inception', 'The Matrix', 'Avatar', 'The Avengers',
                'The Dark Knight', 'Inception', 'Interstellar', 'Fight Club',
                'Forrest Gump', 'Titanic', 'The Lion King',
                'The Shawshank Redemption', 'The Godfather', 'Goodfellas'
            ],
            'Rating': [5, 5, 4, 5, 4, 5, 4, 4, 5, 4, 5, 4, 3, 3, 5, 5, 5, 4]
        }
        return pd.DataFrame(ratings_data)
    
    def _create_user_item_matrix(self):
        """Create a user-item rating matrix for collaborative filtering."""
        matrix = self.user_ratings.pivot_table(
            index='User',
            columns='Movie',
            values='Rating',
            fill_value=0
        )
        return matrix
    
    def _create_genre_matrix(self):
        """Create a genre feature matrix for content-based filtering."""
        # Extract unique genres
        all_genres = set()
        for genres_str in self.movies['Genres']:
            genres = [g.strip() for g in genres_str.split(',')]
            all_genres.update(genres)
        
        all_genres = sorted(list(all_genres))
        
        # Create binary matrix
        genre_matrix = pd.DataFrame(0, index=self.movies['Movie'], columns=all_genres)
        
        for idx, row in self.movies.iterrows():
            genres = [g.strip() for g in row['Genres'].split(',')]
            for genre in genres:
                genre_matrix.loc[row['Movie'], genre] = 1
        
        return genre_matrix
    
    def collaborative_filtering(self, user_id, num_recommendations=5):
        """
        Recommend movies using collaborative filtering.
        Finds users with similar rating patterns and recommends movies they liked.
        
        Args:
            user_id: ID of the user to recommend for
            num_recommendations: Number of recommendations to return
            
        Returns:
            List of tuples (movie_name, score)
        """
        if user_id not in self.user_item_matrix.index:
            return None
        
        # Calculate similarity between users using cosine similarity
        user_similarity = cosine_similarity(self.user_item_matrix)
        user_similarity_df = pd.DataFrame(
            user_similarity,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index
        )
        
        # Get similar users (excluding the user themselves)
        similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:4]
        
        # Get movies rated by similar users
        similar_users_movies = self.user_ratings[self.user_ratings['User'].isin(similar_users.index)]
        similar_users_movies = similar_users_movies.sort_values('Rating', ascending=False)
        
        # Filter out movies already rated by the user
        user_movies = set(self.user_ratings[self.user_ratings['User'] == user_id]['Movie'])
        recommendations = similar_users_movies[~similar_users_movies['Movie'].isin(user_movies)]
        
        # Group by movie and calculate average score
        movie_scores = recommendations.groupby('Movie')['Rating'].mean().sort_values(ascending=False)
        
        return list(zip(movie_scores.head(num_recommendations).index, movie_scores.head(num_recommendations).values))
    
    def content_based_filtering(self, movie_name, num_recommendations=5):
        """
        Recommend movies using content-based filtering.
        Finds movies with similar genres to the given movie.
        
        Args:
            movie_name: Name of the movie to find similar movies for
            num_recommendations: Number of recommendations to return
            
        Returns:
            List of tuples (movie_name, similarity_score)
        """
        if movie_name not in self.genre_matrix.index:
            return None
        
        # Calculate similarity between all movies based on genres
        movie_similarity = cosine_similarity(self.genre_matrix)
        movie_similarity_df = pd.DataFrame(
            movie_similarity,
            index=self.genre_matrix.index,
            columns=self.genre_matrix.index
        )
        
        # Get similarity scores for the given movie
        similarities = movie_similarity_df[movie_name].sort_values(ascending=False)
        
        # Exclude the movie itself and return top recommendations
        recommendations = similarities[similarities.index != movie_name].head(num_recommendations)
        
        return list(zip(recommendations.index, recommendations.values))
    
    def get_movie_list(self):
        """Return list of all available movies."""
        return self.movies['Movie'].tolist()
    
    def get_movies_with_genres(self):
        """Return DataFrame with movies and their genres."""
        return self.movies.copy()
    
    def add_user_ratings(self, user_id, ratings_dict):
        """
        Add or update ratings for a user.
        
        Args:
            user_id: ID of the user
            ratings_dict: Dictionary mapping movie names to ratings
        """
        new_ratings = []
        for movie, rating in ratings_dict.items():
            new_ratings.append({'User': user_id, 'Movie': movie, 'Rating': rating})
        
        new_df = pd.DataFrame(new_ratings)
        
        # Remove existing ratings from this user for these movies
        self.user_ratings = self.user_ratings[
            ~((self.user_ratings['User'] == user_id) & 
              (self.user_ratings['Movie'].isin(ratings_dict.keys())))
        ]
        
        # Add new ratings
        self.user_ratings = pd.concat([self.user_ratings, new_df], ignore_index=True)
        
        # Update matrices
        self.user_item_matrix = self._create_user_item_matrix()
