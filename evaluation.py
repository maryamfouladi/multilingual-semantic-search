from sentence_transformers import SentenceTransformer, util


# Load multilingual sentence embedding model
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


# Positive pairs: Persian and English sentences with similar meanings
positive_pairs = [
    ("من امروز خیلی خسته‌ام.", "I am very tired today."),
    ("امروز احساس خستگی زیادی دارم.", "I feel exhausted today."),
    ("من درباره آینده‌ام نگرانم.", "I am worried about my future."),
    ("امروز هوا خیلی زیباست.", "The weather is beautiful today."),
    ("من دیروز یک لپ‌تاپ جدید خریدم.", "I bought a new laptop yesterday."),
    ("او در حال مطالعه زبان‌شناسی است.", "She is studying linguistics."),
    ("من دوست دارم گیتار بزنم.", "I enjoy playing the guitar."),
    ("امروز باید برای امتحان مطالعه کنم.", "I need to study for the exam today."),
    ("او به موسیقی کلاسیک علاقه دارد.", "She is interested in classical music."),
    ("من می‌خواهم مهارت‌های برنامه‌نویسی خودم را بهتر کنم.", "I want to improve my programming skills."),
]


# Negative pairs: Persian and English sentences with unrelated meanings
negative_pairs = [
    ("من امروز خیلی خسته‌ام.", "I bought a new laptop yesterday."),
    ("امروز احساس خستگی زیادی دارم.", "She is studying linguistics."),
    ("من درباره آینده‌ام نگرانم.", "The weather is beautiful today."),
    ("امروز هوا خیلی زیباست.", "I need to study for the exam today."),
    ("من دیروز یک لپ‌تاپ جدید خریدم.", "I enjoy playing the guitar."),
    ("او در حال مطالعه زبان‌شناسی است.", "She is interested in classical music."),
    ("من دوست دارم گیتار بزنم.", "I am worried about my future."),
    ("امروز باید برای امتحان مطالعه کنم.", "The weather is beautiful today."),
    ("او به موسیقی کلاسیک علاقه دارد.", "I bought a new laptop yesterday."),
    ("من می‌خواهم مهارت‌های برنامه‌نویسی خودم را بهتر کنم.", "I am very tired today."),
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


positive_average = sum(positive_scores) / len(positive_scores)
negative_average = sum(negative_scores) / len(negative_scores)


print("Cross-Lingual Semantic Similarity Evaluation")
print("=" * 55)

print("\nPositive pairs:")
for i, score in enumerate(positive_scores, start=1):
    print(f"Pair {i}: {score:.4f}")

print(f"\nAverage positive similarity: {positive_average:.4f}")


print("\nNegative pairs:")
for i, score in enumerate(negative_scores, start=1):
    print(f"Pair {i}: {score:.4f}")

print(f"\nAverage negative similarity: {negative_average:.4f}")


print("\nSeparation between positive and negative pairs:")
print(f"{positive_average - negative_average:.4f}")


# Simple threshold-based classification
threshold = 0.50

true_positive = sum(score >= threshold for score in positive_scores)
false_negative = sum(score < threshold for score in positive_scores)

true_negative = sum(score < threshold for score in negative_scores)
false_positive = sum(score >= threshold for score in negative_scores)


total = len(positive_scores) + len(negative_scores)
correct = true_positive + true_negative
accuracy = correct / total


print("\nThreshold-based classification")
print("=" * 55)
print(f"Threshold: {threshold:.2f}")
print(f"True positives: {true_positive}")
print(f"False negatives: {false_negative}")
print(f"True negatives: {true_negative}")
print(f"False positives: {false_positive}")
print(f"Accuracy: {accuracy:.4f}")
