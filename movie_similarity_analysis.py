# movie similarity analysis - INST414
# finding the most similar movies to a query using cosine similarity
# features: genre (one-hot), IMDb rating, runtime

import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# load data
# dataset: https://www.kaggle.com/datasets/ashishjangra27/imdb-movies-dataset
# file was too large so i sampled it first:
# head -5001 movies.csv > movies_sample.csv

df = pd.read_csv('movies_sample.csv')
print("shape:", df.shape)

# clean up - remove adult content and missing ratings
df = df[~df['genre'].str.contains('Adult', na=True)].copy()
df = df[df['rating'].notna()].copy()
df = df[df['genre'].notna()].copy()
df = df.reset_index(drop=True)
print("clean shape:", df.shape)

# extract runtime in minutes
df['duration_min'] = df['duration'].str.extract(r'(\d+)').astype(float)

# normalize rating and duration to 0-1
scaler = MinMaxScaler()
df['rating_norm']   = scaler.fit_transform(df[['rating']])
df['duration_norm'] = scaler.fit_transform(df[['duration_min']].fillna(df['duration_min'].median()))

# one-hot encode genres
df['genre_list'] = df['genre'].apply(lambda x: [g.strip() for g in x.split(',')])
mlb = MultiLabelBinarizer()
genre_matrix = mlb.fit_transform(df['genre_list'])

# build feature matrix - weight genres 2x since they matter most
feature_matrix = np.hstack([
    genre_matrix * 2,
    df[['rating_norm', 'duration_norm']].values
])

# compute cosine similarity between all movies
sim_matrix = cosine_similarity(feature_matrix)
print("similarity matrix shape:", sim_matrix.shape)

# function to get top 10 similar movies for a query
def get_top10(query_name):
    matches = df[df['name'].str.contains(query_name, case=False, na=False)]
    if len(matches) == 0:
        print(f"not found: {query_name}")
        return []
    idx = matches.index[0]
    scores = sorted(enumerate(sim_matrix[idx]), key=lambda x: x[1], reverse=True)
    results = [(df.iloc[i]['name'], df.iloc[i]['genre'], df.iloc[i]['rating'], round(s, 4))
               for i, s in scores if i != idx][:10]
    print(f"\ntop 10 similar to: {df.iloc[idx]['name']} ({df.iloc[idx]['genre']}, rating: {df.iloc[idx]['rating']})")
    for rank, (name, genre, rating, score) in enumerate(results, 1):
        print(f"  {rank}. {name} | {genre} | rating: {rating} | similarity: {score}")
    return results

# run for 3 query movies
queries = [('The Dark Knight', '#4e8df5'), ('The Godfather', '#e8a838'), ('Joker', '#e05c5c')]
results = {q: get_top10(q) for q, _ in queries}

# visualize
fig = plt.figure(figsize=(16, 12))
fig.patch.set_facecolor('#f9f6f1')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

for col, (query, color) in enumerate(queries):
    top10  = results[query]
    names  = [r[0][:22] + ('…' if len(r[0]) > 22 else '') for r in top10]
    scores = [r[2] for r in top10]
    ratings= [r[1] for r in top10]

    # similarity bar chart
    ax1 = fig.add_subplot(gs[0, col])
    ax1.set_facecolor('#f9f6f1')
    ax1.barh(list(reversed(names)), list(reversed(scores)), color=color, alpha=0.85, edgecolor='white')
    ax1.set_xlim(min(scores)*0.998, 1.001)
    ax1.set_xlabel('Cosine Similarity', fontsize=8)
    ax1.set_title(f'Similar to:\n"{query}"', fontsize=10, fontweight='bold')
    ax1.spines[['top','right','left']].set_visible(False)
    ax1.tick_params(left=False, labelsize=7.5)

    # similarity vs rating scatter
    ax2 = fig.add_subplot(gs[1, col])
    ax2.set_facecolor('#f9f6f1')
    ax2.scatter(scores, ratings, color=color, alpha=0.8, s=60, edgecolors='white', linewidths=0.5)
    qidx = df[df['name'].str.contains(query, case=False, na=False)].index[0]
    ax2.scatter([1.0], [df.iloc[qidx]['rating']], color='black', zorder=5, s=80)
    ax2.set_xlabel('Cosine Similarity', fontsize=8)
    ax2.set_ylabel('IMDb Rating', fontsize=8)
    ax2.set_title(f'Similarity vs Rating\n(query = black dot)', fontsize=9, fontweight='bold')
    ax2.spines[['top','right']].set_visible(False)
    ax2.tick_params(labelsize=8)

fig.suptitle('Movie Similarity Analysis — Top 10 Most Similar Movies per Query',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('movie_similarity.png', dpi=150, bbox_inches='tight', facecolor='#f9f6f1')
plt.show()
print("\nchart saved.")
