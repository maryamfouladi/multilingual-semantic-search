from sentence_transformers import SentenceTransformer, util


# Load multilingual sentence embedding model
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


# Multilingual sentence dataset
sentences = [
    "من امروز خیلی خسته‌ام.",
    "امروز احساس خستگی زیادی دارم.",
    "I am very tired today.",
    "I feel exhausted today.",
    "امروز هوا خیلی زیباست.",
    "I bought a new laptop yesterday.",
    "She is studying linguistics.",
    "من درباره آینده‌ام نگرانم.",
    "I am worried about my future.",
]


# Create embeddings
embeddings = model.encode(sentences)


print("Multilingual Semantic Search")
print("-" * 40)
print(f"Number of sentences: {len(sentences)}")
print(f"Embedding dimension: {len(embeddings[0])}")
print("-" * 40)


# Semantic search function
def semantic_search(query, top_k=3):
    query_embedding = model.encode(query)

    similarities = util.cos_sim(
        query_embedding,
        embeddings
    )[0]

    top_results = similarities.argsort(
        descending=True
    )[:top_k]

    print("\nQuery:")
    print(query)

    print("\nTop matches:")

    for idx in top_results:
        print(
            f"{similarities[idx].item():.4f} | {sentences[idx]}"
        )


# Interactive search
while True:
    query = input(
        "\nEnter your query (or type 'exit' to quit): "
    )

    if query.lower() == "exit":
        print("Exiting semantic search.")
        break

    semantic_search(query)

