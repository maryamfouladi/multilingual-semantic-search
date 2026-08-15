from sentence_transformers import SentenceTransformer, util


# Load multilingual sentence embedding model
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


# Evaluation dataset
evaluation_pairs = [
    ("من امروز خیلی خسته‌ام.", "I am very tired today."),
    ("امروز احساس خستگی زیادی دارم.", "I feel exhausted today."),
    ("من درباره آینده‌ام نگرانم.", "I am worried about my future."),
]


print("Cross-Lingual Semantic Similarity Evaluation")
print("-" * 50)


for i, (persian, english) in enumerate(evaluation_pairs, start=1):

    embeddings = model.encode([persian, english])

    similarity = util.cos_sim(
        embeddings[0],
        embeddings[1]
    ).item()

    print(f"Pair {i}")
    print(f"Persian:  {persian}")
    print(f"English:  {english}")
    print(f"Similarity: {similarity:.4f}")
    print("-" * 50)
