import streamlit as st
import pandas as pd
import pickle
import difflib
import os

# ---------- Helpers: load data ----------
@st.cache_data
def load_movies(path="movies.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Put movies.csv in same folder as app.py")
    return pd.read_csv(path)

@st.cache_data
def load_similarity(path="similarity.pkl"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Put similarity.pkl in same folder as app.py")
    with open(path, "rb") as f:
        sim = pickle.load(f)
    return sim

movies = load_movies("movies.csv")
similarity = load_similarity("similarity.pkl")

# quick lowercase column for matching
movies["title_lower"] = movies["title"].astype(str).str.lower()

# sanity check
if similarity.shape[0] != len(movies):
    st.error("ERROR: similarity matrix size does not match number of movies in movies.csv. Fix in notebook.")
    st.stop()

# ---------- Recommendation function ----------
def recommend(movie_name: str, top_n: int = 5):
    """
    Return list of recommended movie titles (top_n), excluding the input movie itself.
    Returns [] if movie not found.
    """
    if not movie_name or movie_name.strip() == "":
        return []

    query = movie_name.strip().lower()

    # 1) Direct exact match (case-insensitive)
    matches = movies[movies["title_lower"] == query]
    if len(matches) == 0:
        # 2) Partial match or fuzzy suggestions
        # try contain (partial) match
        contains = movies[movies["title_lower"].str.contains(query, na=False)]
        if len(contains) > 0:
            idx = int(contains.index[0])
        else:
            # 3) fuzzy close match
            close = difflib.get_close_matches(query, movies["title_lower"].tolist(), n=1, cutoff=0.5)
            if close:
                idx = int(movies[movies["title_lower"] == close[0]].index[0])
            else:
                return []
    else:
        # if multiple rows have same title, take first occurrence
        idx = int(matches.index[0])

    # compute distances and exclude the same index (so original movie is NOT recommended)
    distances = list(enumerate(similarity[idx]))
    # filter out the same movie index
    distances = [(i, score) for (i, score) in distances if i != idx]

    # sort by similarity score (descending) and pick top_n
    top = sorted(distances, key=lambda x: x[1], reverse=True)[:top_n]

    recommended_titles = [movies.iloc[i].title for (i, _) in top]
    return recommended_titles

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Movie Recommender", layout="centered")
st.title("🎬 Movie Recommendation System")

st.write("Type a movie name exactly (or approximately) and click Recommend. The app will NOT return the same movie as a recommendation.")

input_movie = st.text_input("Enter movie name", placeholder="e.g. The Dark Knight")
top_k = st.slider("Number of recommendations", 1, 10, 5)

if st.button("Recommend"):
    recs = recommend(input_movie, top_n=top_k)
    if recs:
        st.success(f"Recommendations for **{input_movie.strip()}**:")
        for r in recs:
            st.write("•", r)
    else:
        st.warning("No matching movie found. Try a different title or check spelling.")
