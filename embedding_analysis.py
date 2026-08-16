from sentence_transformers import SentenceTransformer, util


# Load multilingual sentence embedding model
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


# Persian-English sentence pairs
pairs = [
    ("من امروز خیلی خسته‌ام.", "I am very tired today."),
    ("من درباره آینده‌ام نگرانم.", "I am worried about my future."),
    ("او در حال مطالعه زبان‌شناسی است.", "She is studying linguistics.")
]


print("Cross-Lingual Embedding Analysis")
print("=" * 40)


scores = []


for i, (persian, english) in enumerate(pairs, 1):

    persian_embedding = model.encode(persian)
    english_embedding = model.encode(english)

    similarity = util.cos_sim(
        persian_embedding,
        english_embedding
    ).item()

    scores.append(similarity)

    print(f"Pair {i}: {similarity:.4f}")
    print(f"Persian: {persian}")
    print(f"English: {english}")
    print()


print("=" * 40)
print(f"Average similarity: {sum(scores) / len(scores):.4f}")
print(f"Highest similarity: {max(scores):.4f}")
print(f"Lowest similarity: {min(scores):.4f}")
