# Movie Recommendation System — Complete Beginner Guide (VS Code)

A content-based movie recommender using Python, Pandas, and scikit-learn. No GPU or heavy ML knowledge needed.

---

## Step 1: Install Prerequisites

1. **Install Python** (3.9+): https://www.python.org/downloads/ — during install, check "Add Python to PATH"
2. **Install VS Code**: https://code.visualstudio.com/
3. In VS Code, install the **Python extension** (by Microsoft) from the Extensions panel (Ctrl+Shift+X)

Verify install by opening a terminal in VS Code (`` Ctrl+` ``) and running:
```bash
python --version
pip --version
```

---

## Step 2: Set Up Project Folder

```bash
mkdir movie-recommender
cd movie-recommender
code .
```
This opens the folder directly in VS Code.

Create a virtual environment (keeps dependencies isolated):
```bash
python -m venv venv
```
Activate it:
- Windows: `venv\Scripts\activate`
- Mac/Linux: `source venv/bin/activate`

You'll see `(venv)` appear in your terminal prompt when it's active.

---

## Step 3: Install Required Libraries

```bash
pip install pandas numpy scikit-learn
```

- **pandas** — for loading/handling the dataset
- **numpy** — numerical operations
- **scikit-learn** — for the similarity/recommendation logic

---

## Step 4: Get the Dataset

Use the **TMDB 5000 Movie Dataset** (free, beginner-friendly, well-documented) from Kaggle:
- Search "TMDB 5000 Movie Dataset" on Kaggle
- Download `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`
- Place both files in your `movie-recommender` folder

(Alternative: MovieLens dataset — good if you want a *collaborative filtering* version later.)

---

## Step 5: Understand the Approach

We'll build a **content-based recommender**: it recommends movies similar to a given movie based on features like genre, keywords, cast, director, and overview — not user ratings.

**Logic:**
1. Combine relevant text features (genre + keywords + cast + director + overview) into one "tags" column per movie
2. Convert that text into numeric vectors (using `CountVectorizer` or `TF-IDF`)
3. Compute similarity between all movies (**cosine similarity**)
4. For a given movie, return the top N most similar ones

---

## Step 6: Write the Code

Create a file `recommender.py` in VS Code and build it in stages.

### 6a. Load and merge data
```python
import pandas as pd

movies = pd.read_csv('tmdb_5000_movies.csv')
credits = pd.read_csv('tmdb_5000_credits.csv')

movies = movies.merge(credits, on='title')

# Keep only useful columns
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
movies.dropna(inplace=True)
```

### 6b. Clean the JSON-like columns
The `genres`, `keywords`, `cast`, `crew` columns are stored as stringified lists of dictionaries — we need to extract just the names.

```python
import ast

def convert(text):
    return [i['name'] for i in ast.literal_eval(text)]

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

def convert_cast(text):
    return [i['name'] for i in ast.literal_eval(text)][:3]  # top 3 actors

movies['cast'] = movies['cast'].apply(convert_cast)

def get_director(text):
    for i in ast.literal_eval(text):
        if i['job'] == 'Director':
            return [i['name']]
    return []

movies['crew'] = movies['crew'].apply(get_director)
```

### 6c. Create a combined "tags" column
```python
movies['overview'] = movies['overview'].apply(lambda x: x.split())

# remove spaces so "Sam Worthington" becomes "SamWorthington" (avoids mixing first names)
for col in ['genres', 'keywords', 'cast', 'crew']:
    movies[col] = movies[col].apply(lambda x: [i.replace(" ", "") for i in x])

movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

new_df = movies[['movie_id', 'title', 'tags']]
new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x).lower())
```

### 6d. Vectorize and compute similarity
```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

similarity = cosine_similarity(vectors)
```

### 6e. Build the recommend function
```python
def recommend(movie):
    movie_index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    for i in movies_list:
        print(new_df.iloc[i[0]].title)

recommend('Avatar')
```

Run it in the VS Code terminal:
```bash
python recommender.py
```
You should see 5 similar movie titles printed out.

---

## Step 7: (Optional) Improve It

Once the basic version works, try these upgrades:
- Use **TF-IDF Vectorizer** instead of CountVectorizer (weighs rare/important words higher)
- Apply **stemming** (e.g., "action" and "actions" treated the same) using NLTK's `PorterStemmer`
- Add a **poster image** using the TMDB API (fetch by movie ID)
- Build a **Streamlit web app** so it's not just terminal output — this is a great next step for showing it off

Basic Streamlit version:
```bash
pip install streamlit
```
```python
import streamlit as st

st.title('Movie Recommender')
selected_movie = st.selectbox('Select a movie', new_df['title'].values)

if st.button('Recommend'):
    recommend(selected_movie)  # modify to return list instead of print, then st.write() each
```
Run with:
```bash
streamlit run app.py
```

---

## Step 8: Organize for Submission (if it's a college project)

Suggested folder structure:
```
movie-recommender/
├── venv/
├── data/
│   ├── tmdb_5000_movies.csv
│   └── tmdb_5000_credits.csv
├── recommender.py
├── app.py (if using Streamlit)
├── requirements.txt
└── README.md
```

Generate `requirements.txt`:
```bash
pip freeze > requirements.txt
```

In your README, briefly explain:
- Problem statement
- Dataset used
- Approach (content-based filtering, cosine similarity)
- How to run it
- Screenshots/output

---

## Common Beginner Errors & Fixes

| Issue | Fix |
|---|---|
| `ModuleNotFoundError` | Make sure `venv` is activated before running pip install / python |
| `KeyError` on merge | Check column names match exactly (`title` in both CSVs) |
| `ast.literal_eval` error | Some rows may have malformed data — use `dropna()` first |
| Recommender gives odd results | Increase `max_features` in CountVectorizer, or try TF-IDF |

---

## Time Estimate
- Setup + data loading: 30–45 min
- Core recommender logic: 1–2 hours
- Streamlit UI (optional): 1 hour
- Total: a comfortable weekend project

Good luck — this is a genuinely good beginner ML project because it touches data cleaning, feature engineering, and a real algorithm (cosine similarity) without needing deep learning.
