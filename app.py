from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import pickle, numpy as np, os
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

print("Loading model... about 30 seconds")
with open("models/movie_recommender_hybrid.pkl", "rb") as f:
    m = pickle.load(f)

svd           = m["svd_model"]
knn           = m["knn_model"]
alpha         = m["best_alpha"]
id_to_title   = m["id_to_title"]
title_to_idx  = m["title_to_idx"]
tfidf_matrix  = m["tfidf_matrix"]
movies_df     = m["movies_df"]
all_movie_ids = m["all_movie_ids"]
ratings_df    = m["ratings_sample"]
print("Ready!")

@app.get("/recommend/user/{user_id}")
def recommend_user(user_id: int, top_n: int = 10):
    rated      = set(ratings_df[ratings_df["userId"] == user_id]["movieId"])
    candidates = [mid for mid in all_movie_ids if mid not in rated][:3000]
    scores = []
    for mid in candidates:
        s = alpha * svd.predict(user_id, mid).est + \
            (1 - alpha) * knn.predict(user_id, mid).est
        scores.append({
            "movieId" : int(mid),
            "title"   : id_to_title.get(mid, "Unknown"),
            "score"   : round(s, 2)
        })
    return sorted(scores, key=lambda x: x["score"], reverse=True)[:top_n]

@app.get("/recommend/similar")
def recommend_similar(title: str, top_n: int = 10):
    if title not in title_to_idx:
        return {"error": f"Movie not found: {title}"}
    idx   = title_to_idx[title]
    sims  = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    top_i = sims.argsort()[-(top_n + 1):-1][::-1]
    result = movies_df.iloc[top_i][["title", "genres"]].copy()
    result["genres"] = result["genres"].apply(
        lambda x: "|".join(x) if isinstance(x, list) else x
    )
    return result.to_dict(orient="records")

@app.get("/movies/list")
def list_movies():
    return [{"title": t} for t in movies_df["title"].dropna().tolist()]

@app.get("/users/sample")
def sample_users():
    users = ratings_df["userId"].unique().tolist()[:50]
    return [{"userId": int(u)} for u in users]

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")