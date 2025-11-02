from flask import Flask, request, render_template
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Step 1: Load the dataset
df = pd.read_csv("movie_dataset.csv")

# Step 2: Preprocess
features = ['keywords', 'cast', 'genres', 'director']
for feature in features:
    df[feature] = df[feature].fillna('')

def combine_features(row):
    return row['keywords'] + " " + row['cast'] + " " + row['genres'] + " " + row['director']

df["combined_features"] = df.apply(combine_features, axis=1)

# Step 3: Count matrix & similarity matrix
cv = CountVectorizer()
count_matrix = cv.fit_transform(df["combined_features"])
cosine_sim = cosine_similarity(count_matrix)

# Step 4: Helpers
def get_title_from_index(index):
    return df[df.index == index]["title"].values[0]

def get_index_from_title(title):
    result = df[df.title.str.lower() == title.lower()]
    if not result.empty:
        return result["index"].values[0]
    return None

# Routes
@app.route('/')
def home():
    return render_template("index.html")

@app.route('/recommend', methods=['POST'])
def recommend():
    movie_user_likes = request.form['movie']
    index = get_index_from_title(movie_user_likes)

    if index is None:
        return render_template("index.html", error="Movie not found. Try a different title.")

    similar_movies = list(enumerate(cosine_sim[index]))
    sorted_similar_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)

    recommended = []
    for movie in sorted_similar_movies:
        title = get_title_from_index(movie[0])
        if title.lower() != movie_user_likes.lower():
            recommended.append(title)
        if len(recommended) >= 10:
            break

    return render_template("index.html", movie=movie_user_likes, recommendations=recommended)

if __name__ == '__main__':
    app.run(debug=True)