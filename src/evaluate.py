from rag import load_rag
from rouge_score import rouge_scorer

# Load RAG pipeline
qa_chain = load_rag()

# Define dataset with examples
examples = [
    {
        "query": "What are the exclusions under health insurance policy?",
        "reference": "Exclusions include cosmetic surgery, dental treatment, infertility treatment, and any other conditions mentioned in the exclusions section of the policy."
    },
    {
        "query": "What is the waiting period for pre-existing diseases?",
        "reference": "Pre-existing diseases are covered after a waiting period of 4 years under SBI Health Insurance policies."
    }
]

# Initialize ROUGE scorer
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

total_scores = {"rouge1": 0, "rouge2": 0, "rougeL": 0}

for ex in examples:
    # Run query through your RAG pipeline
    result = qa_chain.invoke({"query": ex['query']})
    answer = result["result"]

    # Compute ROUGE scores
    scores = scorer.score(ex["reference"], answer)

    print("\n🔹 Query:", ex["query"])
    print("Reference:", ex["reference"])
    print("Answer:", answer)
    print("ROUGE Scores:", {k: round(v.fmeasure, 3) for k, v in scores.items()})

    # Accumulate for averaging
    for k in total_scores:
        total_scores[k] += scores[k].fmeasure

# Average scores
n = len(examples)
avg_scores = {k: round(v / n, 3) for k, v in total_scores.items()}
print("\n Average ROUGE Scores:", avg_scores)
