import pandas as pd
import os
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

base_dir = os.path.dirname(os.path.abspath(__file__))
data_folder = os.path.join(base_dir, 'data')

def get_path(name):
    return os.path.join(data_folder, name)

print("Завантаження даних та магія стиснення...")

try:
    books_file = 'books.csv' if os.path.exists(get_path('books.csv')) else 'Books.csv'
    ratings_file = 'ratings.csv' if os.path.exists(get_path('ratings.csv')) else 'Ratings.csv'
    
    books = pd.read_csv(get_path(books_file), sep=',', on_bad_lines='skip', encoding='utf-8')
    ratings = pd.read_csv(get_path(ratings_file), sep=',', on_bad_lines='skip', encoding='utf-8')

    books = books[['book_id', 'title']]
    ratings = ratings[['user_id', 'book_id', 'rating']]

    user_counts = ratings['user_id'].value_counts()
    ratings = ratings[ratings['user_id'].isin(user_counts[user_counts >= 50].index)]
    
    pt = ratings.pivot_table(index='book_id', columns='user_id', values='rating').fillna(0)
    
    book_sparse = csr_matrix(pt.values)
    print(f"Матриця стиснена! Розмір: {pt.shape}")

    model_knn = NearestNeighbors(metric='cosine', algorithm='brute')
    model_knn.fit(book_sparse)

    def recommend(book_id):
        if book_id not in pt.index:
            book_id = pt.index[0]
            
        idx = pt.index.get_loc(book_id)
        
        distances, indices = model_knn.kneighbors(pt.iloc[idx, :].values.reshape(1, -1), n_neighbors=6)
        
        orig_title = books[books['book_id'] == book_id]['title'].values[0]
        print(f"\n--- Результат для: {orig_title} ---")
        for i in range(1, len(indices[0])):
            res_id = pt.index[indices[0][i]]
            res_title = books[books['book_id'] == res_id]['title'].values[0]
            print(f"{i}. {res_title}")

    recommend(pt.index[0])

except Exception as e:
    print(f"\nПомилка: {e}")