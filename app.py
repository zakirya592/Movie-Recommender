from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Flask app initialization
app = Flask(__name__)

# Load your dataset
df = pd.read_csv("clustered_df.csv")
overview_tfidf = pickle.load(open("overview_tfidf.pkl",'rb'))


def recommend_movies(title, df, num_recommendations=6):
    if title not in df['Series_Title'].values:
        return "Movie not found in dataset."

    cluster_label = df[df['Series_Title'] == title]['Cluster'].values[0]
    cluster_movies = df[df['Cluster'] == cluster_label]
    movie_vector = overview_tfidf[df[df['Series_Title'] == title].index[0]]
    similarities = cosine_similarity(movie_vector, overview_tfidf[cluster_movies.index]).flatten()
    similar_indices = similarities.argsort()[-(num_recommendations + 1):-1][::-1]
    recommendations = cluster_movies.iloc[similar_indices][['Series_Title', 'Overview', 'IMDB_Rating', 'Poster_Link', 'Genre']]
    return recommendations.reset_index(drop=True)


@app.route('/')
def home():
    movie_list = df['Series_Title'].sort_values().unique()
    return render_template('index.html', movies=movie_list)


@app.route('/recommend', methods=['POST'])
def recommend():
    selected_movie = request.form.get('movie')
    output = recommend_movies(selected_movie, df)
    
    if isinstance(output, str):
        return jsonify({'error': output})
    else:
        recommendations = []
        for _, row in output.iterrows():
            recommendations.append({
                'title': row['Series_Title'],
                'overview': row['Overview'][:50] + '....',
                'rating': row['IMDB_Rating'],
                'poster': row['Poster_Link'],
                'genre': row['Genre']
            })
        return jsonify({'recommendations': recommendations})


if __name__ == '__main__':
    app.run(debug=True)