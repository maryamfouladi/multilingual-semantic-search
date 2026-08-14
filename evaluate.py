from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

evaluation_data = [
    {
        "query": "امروز اصلا انرژی ندارم.",
        "expected": [
            "I feel exhausted today.",
            "امروز احساس خستگی زیادی دارم.",
            "I am very tired today."
        ]
    },
    {
        "query": "خیلی احساس خستگی می‌کنم.",
        "expected": [
            "امروز احساس خستگی زیادی دارم.",
            "من امروز خیلی خسته‌ام.",
            "I am very tired today.",
            "I feel exhausted today."
        ]
    },
    {
        "query": "امروز حال و حوصله ندارم.",
        "expected": [
            "امروز احساس خستگی زیادی دارم.",
            "من امروز خیلی خسته‌ام.",
            "I feel exhausted today."
        ]
    },
    {
        "query": "آینده‌ام من را نگران کرده است.",
        "expected": [
            "من درباره آینده‌ام نگرانم.",
            "I am worried about my future."
        ]
    },
    {
        "query": "نگران اتفاقاتی هستم که ممکن است در آینده بیفتد.",
        "expected": [
            "من درباره آینده‌ام نگرانم.",
            "I am worried about my future."
        ]
    },
    {
        "query": "فکر کردن به آینده اضطراب‌آور است.",
        "expected": [
            "من درباره آینده‌ام نگرانم.",
            "I am worried about my future."
        ]
    },
    {
        "query": "امروز هوا خیلی قشنگه.",
        "expected": [
            "امروز هوا خیلی زیباست.",
            "The weather is beautiful today."
        ]
    },
    {
        "query": "هوای امروز واقعاً دلپذیر است.",
        "expected": [
            "امروز هوا خیلی زیباست.",
            "The weather is beautiful today."
        ]
    },
    {
        "query": "دیروز یک کامپیوتر قابل حمل جدید خریدم.",
        "expected": [
            "من دیروز یک لپ‌تاپ جدید خریدم.",
            "I bought a new laptop yesterday."
        ]
    },
    {
        "query": "روز گذشته برای خودم یک لپ‌تاپ تازه خریدم.",
        "expected": [
            "من دیروز یک لپ‌تاپ جدید خریدم.",
            "I bought a new laptop yesterday."
        ]
    },
    {
        "query": "او مشغول خواندن مطالب مربوط به زبان‌شناسی است.",
        "expected": [
            "او در حال مطالعه زبان‌شناسی است.",
            "She is studying linguistics."
        ]
    },
    {
        "query": "او دارد زبان‌شناسی می‌خواند.",
        "expected": [
            "او در حال مطالعه زبان‌شناسی است.",
            "She is studying linguistics."
        ]
    },
    {
        "query": "او در زمینه زبان‌شناسی مطالعه می‌کند.",
        "expected": [
            "او در حال مطالعه زبان‌شناسی است.",
            "She is studying linguistics."
        ]
    },
    {
        "query": "I have no energy today.",
        "expected": [
            "I feel exhausted today.",
            "امروز احساس خستگی زیادی دارم.",
            "I am very tired today."
        ]
    },
    {
        "query": "I am concerned about what will happen in the future.",
        "expected": [
            "من درباره آینده‌ام نگرانم.",
            "I am worried about my future."
        ]
    }
]

sentences = [
    "من امروز خیلی خسته‌ام.",
    "امروز احساس خستگی زیادی دارم.",
    "I am very tired today.",
    "I feel exhausted today.",
    "امروز هوا خیلی زیباست.",
    "The weather is beautiful today.",
    "I bought a new laptop yesterday.",
    "من دیروز یک لپ‌تاپ جدید خریدم.",
    "She is studying linguistics.",
    "او در حال مطالعه زبان‌شناسی است.",
    "من درباره آینده‌ام نگرانم.",
    "I am worried about my future."
]

embeddings = model.encode(sentences)

top1_correct = 0
top3_correct = 0
reciprocal_ranks = []

for item in evaluation_data:

    query_embedding = model.encode(item["query"])

    similarities = util.cos_sim(
        query_embedding,
        embeddings
    )[0]

    top_results = similarities.argsort(
        descending=True
    )[:3]

    ranked_results = [sentences[idx] for idx in top_results]

    top1_match = ranked_results[0] in item["expected"]
    top3_match = any(
        result in item["expected"]
        for result in ranked_results
    )

    if top1_match:
        top1_correct += 1

    if top3_match:
        top3_correct += 1

    rank = None

    for i, result in enumerate(ranked_results, start=1):
        if result in item["expected"]:
            rank = i
            break

    if rank is not None:
        reciprocal_ranks.append(1 / rank)
    else:
        reciprocal_ranks.append(0)

    print("\nQuery:")
    print(item["query"])

    print("\nTop 3 results:")

    for i, idx in enumerate(top_results, start=1):
        print(
            f"{i}. {similarities[idx].item():.4f} | {sentences[idx]}"
        )

    print(f"\nTop-1 match: {top1_match}")
    print(f"Top-3 match: {top3_match}")
    print(f"First acceptable result rank: {rank}")

top1_accuracy = top1_correct / len(evaluation_data)
top3_accuracy = top3_correct / len(evaluation_data)
mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

print("\n" + "=" * 40)
print(f"Top-1 Accuracy: {top1_accuracy:.2%}")
print(f"Top-3 Accuracy: {top3_accuracy:.2%}")
print(f"MRR: {mrr:.4f}")
print("=" * 40)
