from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# CV text
cv_text = """
Python
Machine Learning
Deep Learning
SQL
Pandas
"""

# Job offer text
job_text = """
Looking for a Data Scientist with Python, SQL,
Machine Learning and Deep Learning experience.
"""

# Convert text to embeddings
cv_embedding = model.encode([cv_text])
job_embedding = model.encode([job_text])

# Similarity
similarity = cosine_similarity(cv_embedding, job_embedding)[0][0]

# Score
score = round(similarity * 100, 2)

print(f"Match Score: {score}%")