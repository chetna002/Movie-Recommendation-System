import streamlit as st
import pandas as pd
import pickle
import requests
import base64

# ✅ OMDb API Key
API_KEY = '98fb131d'   # replace with your OMDb key if you get a new one

# ✅ Load saved objects
with open('tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

with open('cosine_sim.pkl', 'rb') as f:
    cosine_sim = pickle.load(f)

df = pd.read_pickle('movies_df.pkl')

# Create a Series to map movie titles to indices
indices = pd.Series(df.index, index=df['title']).drop_duplicates()

# ✅ Fetch poster function from OMDb
def fetch_poster(title):
    url = f"http://www.omdbapi.com/?t={title}&apikey={API_KEY}"
    response = requests.get(url)
    data = response.json()
    if 'Poster' in data and data['Poster'] != 'N/A':
        return data['Poster']
    else:
        return "https://via.placeholder.com/500x750?text=No+Image"

# ✅ Recommend function
def recommend(title, num_recommendations=5):
    if title not in indices:
        return [], []
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:num_recommendations+1]
    movie_indices = [i[0] for i in sim_scores]
    
    movie_titles = df['title'].iloc[movie_indices].tolist()
    movie_posters = [fetch_poster(movie) for movie in movie_titles]
    
    return movie_titles, movie_posters

# ✅ Streamlit config
st.set_page_config(page_title="🎬 Movie Recommendation System", layout="wide")

# ✅ Load background image as base64
with open("movie.jpg", "rb") as img_file:
    img_base64 = base64.b64encode(img_file.read()).decode()

# ✅ Custom CSS
st.markdown(f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{img_base64}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        color: white;
        font-family: 'Segoe UI', sans-serif;
    }}
    .stApp::before {{
        content: "";
        position: fixed;
        top: 0; left: 0; right: 0; bottom: 0;
        background-color: rgba(0,0,0,0.5);  /* dark overlay */
        z-index: -1;
    }}
    .custom-title {{
        font-size: 3.2rem;
        color: #FFD700;
        text-align: center;
        margin-bottom: 30px;
        text-shadow: 3px 3px 8px black;
        font-weight: 900;
    }}
    label {{
        color: #FFD700 !important;
        font-weight: 600;
        font-size: 1.1rem;
    }}
    .movie-card {{
        background-color: rgba(0, 0, 0, 0.6);
        padding: 8px;
        border-radius: 8px;
        text-align: center;
        border: 1px solid #FFD700;
        margin-top: 5px;
    }}
    </style>
    <h1 class="custom-title">🎬 Movie Recommendation System</h1>
""", unsafe_allow_html=True)

# ✅ UI
movie_list = df['title'].dropna().unique()
selected_movie = st.selectbox("Select a movie to get recommendations:", movie_list)

if st.button("✨ Show Recommendations"):
    recommended_titles, recommended_posters = recommend(selected_movie)
    st.subheader("✨ Recommended movies:")
    
    if recommended_titles:
        cols = st.columns(len(recommended_titles))
        for col, title, poster in zip(cols, recommended_titles, recommended_posters):
         with col:
             st.image(poster, use_container_width=True)
             st.markdown(f'<div class="movie-card">{title}</div>', unsafe_allow_html=True)

    else:
        st.write("No recommendations found.")
