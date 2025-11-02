from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

text = ["London Paris London","Paris Paris London"]
cv = CountVectorizer()

count_matrices = cv.fit_transform(text)

comparator = cosine_similarity(count_matrices)
print(comparator)