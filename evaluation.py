from sentence_transformers import SentenceTransformer, util


# Load multilingual sentence embedding model
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


# Positive pairs: sentences with similar meanings
positive_pairs = [
    ("من امروز خیلی خسته‌ام.", "I am very tired today."),
    ("امروز احساس خستگی زیادی دارم.", "I feel exhausted today."),
    ("من درباره آینده‌ام نگرانم.", "I am worried about my future."),
]


# Negative pairs: sentences with unrelated meanings
negative_pairs = [
    ("من امروز خیلی خسته‌ام.", "I bought a new laptop yesterday."),
    ("امروز احساس خستگی زیادی دارم.", "She is studying linguistics."),
    ("من درباره آینده‌ام نگرانم.", "امروز هوا خیلی زیباست."),
]


def calculate_similarities(pairs):
    scores = []

    for sentence_a, sentence_b in pairs:
        embeddings = model.encode([sentence_a, sentence_b])

        similarity = util.cos_sim(
            embeddings[0],
            embeddings[1]
        ).item()

        scores.append(similarity)

    return scores


positive_scores = calculate_similarities(positive_pairs)
negative_scores = calculate_similarities(negative_pairs)


print("Cross-Lingual Semantic Similarity Evaluation")
print("=" * 55)

print("\nPositive pairs:")
for i, score in enumerate(positive_scores, start=1):
    print(f"Pair {i}: {score:.4f}")

print(f"Average positive similarity: {sum(positive_scores) / len(positive_scores):.4f}")


print("\nNegative pairs:")
for i, score in enumerate(negative_scores, start=1):
    print(f"Pair {i}: {score:.4f}")

print(f"Average negative similarity: {sum(negative_scores) / len(negative_scores):.4f}")


positive_average = sum(positive_scores) / len(positive_scores)
negative_average = sum(negative_scores) / len(negative_scores)

print("\nSeparation between positive and negative pairs:")
print(f"{positive_average - negative_average:.4f}")
