import streamlit as st
import pandas as pd
import ast
import random
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Cinematch | Movie Recommender", page_icon="🎬", layout="wide")

# Custom CSS for Light Theme, Dropdown fixes, Blue Uiverse Star Button, and Share Tooltip Component
st.markdown("""
    <style>
    /* Base background - Clean White */
    .main, .stApp {
        background-color: #ffffff !important;
        color: #111111 !important;
    }
    
    /* Headings - Dark Blue / High Contrast */
    h1, h2, h3 {
        color: #1e3c72 !important;
    }
    h4, h5, h6 {
        color: #2a5298 !important;
    }
    
    /* Standard text and labels - Dark for light theme */
    p, label, small, span {
        color: #222222 !important;
    }

    /* Expander / Side Headings */
    summary, summary p, summary span, div[data-testid="stExpander"] summary {
        color: #1e3c72 !important;
        font-weight: bold !important;
    }
    
    /* Dropdown container & menu list fixes for light theme */
    div[data-baseweb="select"] > div {
        background-color: #f0f2f6 !important;
        color: #111111 !important;
    }
    div[data-baseweb="popover"], div[role="listbox"], ul[role="listbox"] {
        background-color: #ffffff !important;
        border: 1px solid #dcdcdc !important;
    }
    div[role="listbox"] div, ul[role="listbox"] li, div[role="option"] {
        background-color: #ffffff !important;
        color: #111111 !important;
    }
    div[role="listbox"] span, ul[role="listbox"] span, div[role="option"] span {
        color: #111111 !important;
    }
    div[role="listbox"] div:hover, ul[role="listbox"] li:hover, div[role="option"]:hover {
        background-color: #1e3c72 !important;
        color: #ffffff !important;
    }
    div[role="listbox"] div:hover span, ul[role="listbox"] li:hover span, div[role="option"]:hover span {
        color: #ffffff !important;
    }
    
    /* Movie Card */
    .movie-card {
        background-color: #f8f9fa;
        border: 1px solid #dcdcdc;
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-bottom: 15px;
        min-height: 120px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .movie-title {
        font-size: 16px;
        font-weight: 600;
        color: #111111 !important;
    }

    /* Uiverse Blue Star Button Styling */
    .stButton > button {
        position: relative;
        padding: 12px 35px;
        background: #3b82f6 !important;
        font-size: 17px !important;
        font-weight: 500 !important;
        color: #ffffff !important;
        border: 3px solid #3b82f6 !important;
        border-radius: 8px !important;
        box-shadow: 0 0 0 rgba(59, 130, 246, 0.55) !important;
        transition: all 0.3s ease-in-out !important;
        cursor: pointer;
        width: 100%;
    }

    .stButton > button:hover {
        background: transparent !important;
        color: #3b82f6 !important;
        box-shadow: 0 0 25px rgba(59, 130, 246, 0.55) !important;
        transform: scale(1.02);
    }

    /* Uiverse Tooltip Share Widget CSS */
    .tooltip-container {
        position: relative;
        display: inline-block;
        font-family: "Arial", sans-serif;
        overflow: visible;
        margin: 15px 0;
    }

    .button-content {
        display: flex;
        align-items: center;
        justify-content: center;
        background: linear-gradient(135deg, #3b82f6, #1d4ed8);
        color: white;
        padding: 14px 28px;
        border-radius: 50px;
        cursor: pointer;
        transition: background 0.4s cubic-bezier(0.25, 0.8, 0.25, 1), transform 0.3s ease, box-shadow 0.4s ease;
        box-shadow: 0 8px 15px rgba(0, 0, 0, 0.1);
        position: relative;
        z-index: 10;
        overflow: hidden;
        text-decoration: none;
    }

    .button-content:hover {
        background: linear-gradient(135deg, #1d4ed8, #3b82f6);
        box-shadow: 0 12px 24px rgba(0, 0, 0, 0.2);
        transform: translateY(-4px) scale(1.03);
    }

    .text {
        font-size: 18px !important;
        font-weight: 600;
        margin-right: 12px;
        white-space: nowrap;
        color: #ffffff !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
    }

    .share-icon {
        fill: white;
        width: 20px;
        height: 20px;
        transition: transform 0.4s cubic-bezier(0.68, -0.55, 0.265, 1.55), fill 0.3s ease;
    }

    .button-content:hover .share-icon {
        transform: rotate(180deg) scale(1.1);
    }

    .tooltip-content {
        position: absolute;
        top: 102%;
        left: 50%;
        transform: translateX(-50%) scale(0.8);
        border-radius: 15px;
        padding: 22px;
        box-shadow: 0 15px 30px rgba(0, 0, 0, 0.2);
        opacity: 0;
        visibility: hidden;
        transition: opacity 0.5s cubic-bezier(0.68, -0.55, 0.265, 1.55), transform 0.5s cubic-bezier(0.68, -0.55, 0.265, 1.55), visibility 0.5s ease;
        z-index: 100;
        pointer-events: none;
        backdrop-filter: blur(10px);
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid #dcdcdc;
    }

    .tooltip-container:hover .tooltip-content {
        opacity: 1;
        visibility: visible;
        transform: translateX(-50%) scale(1);
        pointer-events: auto;
    }

    .social-icons {
        display: flex;
        justify-content: space-between;
        gap: 12px;
    }

    .social-icon {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 48px;
        height: 48px;
        border-radius: 50%;
        background: #f0f0f0;
        transition: transform 0.4s cubic-bezier(0.68, -0.55, 0.265, 1.55), background 0.3s ease, box-shadow 0.4s ease;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        text-decoration: none;
    }

    .social-icon svg {
        width: 24px;
        height: 24px;
        fill: #333;
    }

    .social-icon:hover {
        transform: translateY(-5px) scale(1.1);
        box-shadow: 0 10px 20px rgba(0, 0, 0, 0.15);
    }

    .social-icon.twitter:hover {
        background: linear-gradient(135deg, #1da1f2, #1a91da);
    }
    .social-icon.twitter:hover svg { fill: white; }

    .social-icon.facebook:hover {
        background: linear-gradient(135deg, #1877f2, #165ed0);
    }
    .social-icon.facebook:hover svg { fill: white; }

    .social-icon.linkedin:hover {
        background: linear-gradient(135deg, #0077b5, #005e94);
    }
    .social-icon.linkedin:hover svg { fill: white; }

    .tooltip-content::before {
        content: "";
        position: absolute;
        top: -10px;
        left: 50%;
        transform: translateX(-50%);
        border-width: 0 10px 10px 10px;
        border-style: solid;
        border-color: transparent transparent rgba(255, 255, 255, 0.95) transparent;
        filter: drop-shadow(0 -3px 3px rgba(0, 0, 0, 0.1));
    }
    </style>
""", unsafe_allow_html=True)

@st.cache(allow_output_mutation=True)
def load_data():
    movies = pd.read_csv('archive/tmdb_5000_movies.csv')
    credits = pd.read_csv('archive/tmdb_5000_credits.csv')
    movies = movies.merge(credits, on='title')
    
    df_info = movies[['title', 'overview', 'genres', 'vote_average', 'vote_count', 'release_date', 'runtime']].copy()
    
    movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    movies.dropna(inplace=True)

    def convert(text):
        L = []
        for i in ast.literal_eval(text):
            L.append(i['name'])
        return L

    def convert3(text):
        L = []
        counter = 0
        for i in ast.literal_eval(text):
            if counter != 3:
                L.append(i['name'])
                counter += 1
            else:
                break
        return L

    def fetch_director(text):
        L = []
        for i in ast.literal_eval(text):
            if i['job'] == 'Director':
                L.append(i['name'])
                break
        return L

    movies['genres_list'] = movies['genres'].apply(convert)
    movies['genres'] = movies['genres_list'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['keywords'] = movies['keywords'].apply(convert).apply(lambda x: [i.replace(" ", "") for i in x])
    movies['cast'] = movies['cast'].apply(convert3).apply(lambda x: [i.replace(" ", "") for i in x])
    movies['crew'] = movies['crew'].apply(fetch_director).apply(lambda x: [i.replace(" ", "") for i in x])

    movies['overview'] = movies['overview'].apply(lambda x: x.split())
    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

    new_df = movies[['movie_id', 'title', 'tags', 'genres_list']].copy()
    new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x)).apply(lambda x: x.lower())

    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(new_df['tags']).toarray()
    similarity = cosine_similarity(vectors)
    
    return new_df, similarity, df_info

with st.spinner('Loading database... 🍿'):
    new_df, similarity, df_info = load_data()

# Navigation State & Session States
if 'page' not in st.session_state:
    st.session_state.page = "home"
if 'selected_movie' not in st.session_state:
    st.session_state.selected_movie = ""
if 'watchlist' not in st.session_state:
    st.session_state.watchlist = []
if 'reviews' not in st.session_state:
    st.session_state.reviews = {}

def trigger_rerun():
    if hasattr(st, 'rerun'):
        st.rerun()
    else:
        st.experimental_rerun()

# --- PAGE 1: HOME & SEARCH ---
if st.session_state.page == "home":
    st.markdown("<h1 style='text-align: center;'>🎬 Cinematch AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center;'>Search movies, use advanced filters, manage your watchlist, or try 'Surprise Me'!</p>", unsafe_allow_html=True)
    st.markdown("---")

    # Watchlist Expander
    with st.expander("📌 My Watchlist & Saved Favorites"):
        if st.session_state.watchlist:
            for item in st.session_state.watchlist:
                col_w1, col_w2 = st.columns([4, 1])
                col_w1.write(item)
                if col_w2.button("Remove", key=f"rem_{item}"):
                    st.session_state.watchlist.remove(item)
                    trigger_rerun()
        else:
            st.info("Your watchlist is empty. Add movies from their detail pages!")

    # Surprise Me / Random Movie Generator Feature
    col_rand1, col_rand2 = st.columns([1, 4])
    with col_rand1:
        if st.button("🎲 Surprise Me!"):
            random_movie = random.choice(new_df['title'].values)
            st.session_state.selected_movie = random_movie
            st.session_state.page = "details"
            trigger_rerun()
    with col_rand2:
        st.write("")

    # 1. Search Bar at Top
    search_query = st.text_input("🔍 Search for a specific movie:", "")

    if search_query:
        match = new_df[new_df['title'].str.contains(search_query, case=False, na=False)]
        if not match.empty:
            exact_match = match.iloc[0]['title']
            st.success(f"Found match: **{exact_match}**")
            if st.button(f"View details for {exact_match}"):
                st.session_state.selected_movie = exact_match
                st.session_state.page = "details"
                trigger_rerun()

    # 2. Genre Buttons Row
    st.markdown("### 🏷️ Top Genres (Click to view Top 10 Rated Movies):")
    all_genres = sorted(list(set([genre for sublist in new_df['genres_list'] for genre in sublist])))

    if 'selected_genre' not in st.session_state:
        st.session_state.selected_genre = "All"

    genre_cols = st.columns(min(len(all_genres) + 1, 8))
    if genre_cols[0].button("All"):
        st.session_state.selected_genre = "All"

    for idx, genre in enumerate(all_genres[:7]):
        if genre_cols[idx + 1].button(genre):
            st.session_state.selected_genre = genre

    st.markdown(f"**Active Genre Filter:** `{st.session_state.selected_genre}`")
    st.markdown("---")

    # If a specific genre is selected, display Top 10 movies by rating with brief synopsis
    if st.session_state.selected_genre != "All":
        st.markdown(f"### 🏆 Top 10 Movies in '{st.session_state.selected_genre}' (by Rating)")
        
        genre_filtered = df_info[df_info['genres'].apply(lambda x: st.session_state.selected_genre in str(x))]
        top_genre_movies = genre_filtered.sort_values(by='vote_average', ascending=False).head(10)
        
        for idx, row in top_genre_movies.iterrows():
            col_a, col_b, col_c = st.columns([3, 1, 1])
            col_a.markdown(f"**{row['title']}** (Rating: ⭐ {row.get('vote_average', 'N/A')}/10)<br><small>{str(row.get('overview', ''))[:150]}...</small>", unsafe_allow_html=True)
            if col_b.button("View Details", key=f"btn_{row['title']}"):
                st.session_state.selected_movie = row['title']
                st.session_state.page = "details"
                trigger_rerun()
            col_c.write("")
        st.markdown("---")

    # General Selection Section
    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.expander("⚙️ Advanced Filter & Sort Options"):
        min_rating = st.slider("Minimum Rating Threshold", 0.0, 10.0, 0.0, 0.5)
        sort_by_popular = st.checkbox("Sort collection by Vote Count / Popularity")

    col1, col2 = st.columns([3, 1])

    with col1:
        filtered_df = df_info.copy()
        if st.session_state.selected_genre != "All":
            filtered_df = filtered_df[filtered_df['genres'].apply(lambda x: st.session_state.selected_genre in str(x))]
        
        filtered_df = filtered_df[filtered_df['vote_average'] >= min_rating]
        if sort_by_popular:
            filtered_df = filtered_df.sort_values(by='vote_count', ascending=False)
            
        movie_options = filtered_df['title'].values if len(filtered_df) > 0 else new_df['title'].values
        selected_movie_name = st.selectbox(
            '✨ Select a movie from collection:',
            movie_options
        )

    with col2:
        st.write("")
        st.write("")
        if st.button('View Details & More'):
            st.session_state.selected_movie = selected_movie_name
            st.session_state.page = "details"
            trigger_rerun()

# --- PAGE 2: MOVIE DETAILS & RECOMMENDATIONS ---
elif st.session_state.page == "details":
    if st.button("⬅️ Back to Home"):
        st.session_state.page = "home"
        trigger_rerun()

    movie_name = st.session_state.selected_movie
    match_row = df_info[df_info['title'].str.lower() == movie_name.lower()]

    st.markdown(f"<h1>📽️ {movie_name}</h1>", unsafe_allow_html=True)
    
    if not match_row.empty:
        row = match_row.iloc[0]
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("⭐ Rating", f"{row.get('vote_average', 'N/A')} / 10")
        c2.metric("🗳️ Votes", f"{row.get('vote_count', 'N/A'):,}" if pd.notnull(row.get('vote_count')) else "N/A")
        c3.metric("📅 Release Date", str(row.get('release_date', 'N/A')))
        c4.metric("⏱️ Runtime", f"{int(row.get('runtime'))} mins" if pd.notnull(row.get('runtime')) else "N/A")

        st.markdown("### 📖 Movie Synopsis")
        st.write(row.get('overview', 'No synopsis available.'))

        # Watchlist Toggle Action
        if movie_name not in st.session_state.watchlist:
            if st.button("➕ Add to Watchlist"):
                st.session_state.watchlist.append(movie_name)
                st.success(f"Added {movie_name} to your watchlist!")
                trigger_rerun()
        else:
            if st.button("✔️ Remove from Watchlist"):
                st.session_state.watchlist.remove(movie_name)
                st.warning(f"Removed {movie_name} from your watchlist.")
                trigger_rerun()

        # User Review & Rating Submission Feature
        st.markdown("---")
        st.markdown("### ✍️ User Reviews & Ratings")
        
        with st.form(key='review_form'):
            user_rating = st.slider("Your Rating", 1, 10, 8)
            user_comment = st.text_area("Write a review:")
            submit_review = st.form_submit_button("Submit Review")
            
            if submit_review and user_comment:
                if movie_name not in st.session_state.reviews:
                    st.session_state.reviews[movie_name] = []
                st.session_state.reviews[movie_name].append({"rating": user_rating, "comment": user_comment})
                st.success("Review added successfully!")

        # Display saved reviews for this movie
        if movie_name in st.session_state.reviews and st.session_state.reviews[movie_name]:
            for rev in st.session_state.reviews[movie_name]:
                st.info(f"⭐ **{rev['rating']}/10** - {rev['comment']}")
        else:
            st.write("No user reviews yet. Be the first to review!")

        # Tooltip Share Widget Component inserted right after reviews section
        st.markdown("""
            <div class="tooltip-container">
              <div class="button-content">
                <span class="text">Share Movie</span>
                <svg class="share-icon" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
                  <path d="M18 16.08c-.76 0-1.44.3-1.96.77L8.91 12.7c.05-.23.09-.46.09-.7s-.04-.47-.09-.7l7.05-4.11c.54.5 1.25.81 2.04.81 1.66 0 3-1.34 3-3s-1.34-3-3-3-3 1.34-3 3c0 .24.04.47.09.7L8.04 9.81C7.5 9.31 6.79 9 6 9c-1.66 0-3 1.34-3 3s1.34 3 3 3c.79 0 1.5-.31 2.04-.81l7.12 4.16c-.05.21-.08.43-.08.65 0 1.61 1.31 2.92 2.92 2.92 1.61 0 2.92-1.31 2.92-2.92s-1.31-2.92-2.92-2.92z"/>
                </svg>
              </div>
              <div class="tooltip-content">
                <div class="social-icons">
                  <a href="#" class="social-icon twitter" title="Twitter">
                    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M24 4.557c-.883.392-1.832.656-2.828.775 1.017-.609 1.798-1.574 2.165-2.724-.951.564-2.005.974-3.127 1.195-.897-.957-2.178-1.555-3.594-1.555-3.179 0-5.515 2.966-4.797 6.045-4.091-.205-7.719-2.165-10.148-5.144-1.29 2.213-.669 5.108 1.523 6.574-.806-.026-1.566-.247-2.229-.616-.054 2.281 1.581 4.415 3.949 4.89-.693.188-1.452.232-2.224.084.626 1.956 2.444 3.379 4.6 3.419-2.07 1.623-4.678 2.348-7.29 2.04 2.179 1.397 4.768 2.212 7.548 2.212 9.142 0 14.307-7.721 13.995-14.646.962-.695 1.797-1.562 2.457-2.549z"/></svg>
                  </a>
                  <a href="#" class="social-icon facebook" title="Facebook">
                    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M9 8h-3v4h3v12h5v-12h3.642l.358-4h-4v-1.667c0-.955.192-1.333 1.115-1.333h2.885v-5h-3.808c-3.596 0-5.192 1.583-5.192 4.615v3.385z"/></svg>
                  </a>
                  <a href="#" class="social-icon linkedin" title="LinkedIn">
                    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M4.98 3.5c0 1.381-1.11 2.5-2.48 2.5s-2.48-1.119-2.48-2.5c0-1.38 1.11-2.5 2.48-2.5s2.48 1.12 2.48 2.5zm.02 4.5h-5v16h5v-16zm7.982 0h-4.968v16h4.969v-8.399c0-4.67 6.029-5.052 6.029 0v8.399h4.988v-10.131c0-7.88-8.922-7.593-11.018-3.714v-2.155z"/></svg>
                  </a>
                </div>
              </div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🌟 Recommended Movies")

    def recommend(movie):
        try:
            movie_index = new_df[new_df['title'].str.lower() == movie.lower()].index[0]
            distances = similarity[movie_index]
            movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
            return [new_df.iloc[i[0]].title for i in movies_list]
        except IndexError:
            return []

    recommendations = recommend(movie_name)
    if recommendations:
        cols = st.columns(5)
        for idx, rec in enumerate(recommendations):
            with cols[idx]:
                st.markdown(f"""
                    <div class="movie-card">
                        <div class="movie-title">🍿<br>{rec}</div>
                    </div>
                """, unsafe_allow_html=True)