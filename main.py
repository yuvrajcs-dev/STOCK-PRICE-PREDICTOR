import sys
import os

sys.path.append(os.path.dirname(__file__))
from recommendation_engine import RecommendationEngine

def main():
    print("=" * 60)
    print("🎬 Movie Recommendation System - Command Line Interface")
    print("=" * 60)
    
    # Initialize the recommendation engine
    engine = RecommendationEngine()
    
    # Display all available movies
    print("\n📽️ Available Movies:")
    print("-" * 60)
    movies = engine.get_movie_list()
    for idx, movie in enumerate(movies, 1):
        print(f"{idx}. {movie}")
    
    print("\n" + "=" * 60)
    print("METHOD 1: COLLABORATIVE FILTERING")
    print("=" * 60)
    print("\nCollaborative Filtering recommends movies based on")
    print("ratings from users with similar preferences.\n")
    
    user_id = 1
    num_recommendations = 5
    print(f"Getting {num_recommendations} recommendations for User {user_id}...")
    collab_recommendations = engine.collaborative_filtering(user_id, num_recommendations)
    
    if collab_recommendations:
        print(f"\n✓ Top {num_recommendations} Recommended Movies:")
        for idx, (movie, score) in enumerate(collab_recommendations, 1):
            print(f"   {idx}. {movie:30} | Score: {score:.2f}")
    else:
        print("No recommendations available using collaborative filtering.")
    
    print("\n" + "=" * 60)
    print("METHOD 2: CONTENT-BASED FILTERING")
    print("=" * 60)
    print("\nContent-Based Filtering recommends movies based on")
    print("similarity to movies the user already likes.\n")
    
    movie_name = movies[0]  # Start with first movie
    num_recommendations = 5
    print(f"Finding movies similar to: {movie_name}")
    print(f"Getting {num_recommendations} recommendations...\n")
    
    content_recommendations = engine.content_based_filtering(movie_name, num_recommendations)
    
    if content_recommendations:
        print(f"✓ Top {num_recommendations} Similar Movies:")
        for idx, (movie, similarity) in enumerate(content_recommendations, 1):
            print(f"   {idx}. {movie:30} | Similarity: {similarity:.2f}")
    else:
        print("No recommendations available using content-based filtering.")
    
    print("\n" + "=" * 60)
    print("✓ Recommendation process completed!")
    print("Run 'streamlit run app.py' for the interactive web interface.")
    print("=" * 60)

if __name__ == "__main__":
    main()

    # Train model
    model = train_model(X_train, y_train)
    print("Model trained")

    # Predict
    predictions = predict(model, X_test)

    # Evaluate
    mse = mean_squared_error(y_test, predictions)
    print(f"Mean Squared Error: {mse}")

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(y_test.values, label='Actual')
    plt.plot(predictions, label='Predicted')
    plt.legend()
    plt.savefig('prediction_plot.png')
    print("Plot saved as prediction_plot.png")

if __name__ == "__main__":
    main()