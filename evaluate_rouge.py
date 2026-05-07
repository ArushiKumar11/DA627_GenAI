"""
Basic Evaluation Script for Multimodal Audio Meeting Summarization

This script evaluates generated meeting summaries against reference summaries
using ROUGE metrics.

Expected input files:
1. references.json
2. predictions.json

Both files should contain data in this format:

[
    {
        "meeting_id": "meeting_001",
        "summary": "Reference or generated summary text here."
    }
]

references.json  -> human-written summaries
predictions.json -> model-generated summaries
"""

import json
from rouge_score import rouge_scorer
from statistics import mean


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_rouge(reference_file, prediction_file):
    references = load_json(reference_file)
    predictions = load_json(prediction_file)

    reference_dict = {
        item["meeting_id"]: item["summary"]
        for item in references
    }

    prediction_dict = {
        item["meeting_id"]: item["summary"]
        for item in predictions
    }

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []

    for meeting_id, reference_summary in reference_dict.items():
        if meeting_id not in prediction_dict:
            print(f"Skipping {meeting_id}: prediction not found")
            continue

        generated_summary = prediction_dict[meeting_id]

        scores = scorer.score(reference_summary, generated_summary)

        rouge1_scores.append(scores["rouge1"].fmeasure)
        rouge2_scores.append(scores["rouge2"].fmeasure)
        rougeL_scores.append(scores["rougeL"].fmeasure)

        print(f"\nMeeting ID: {meeting_id}")
        print(f"ROUGE-1: {scores['rouge1'].fmeasure:.4f}")
        print(f"ROUGE-2: {scores['rouge2'].fmeasure:.4f}")
        print(f"ROUGE-L: {scores['rougeL'].fmeasure:.4f}")

    print("\n===== Average ROUGE Scores =====")
    print(f"Average ROUGE-1: {mean(rouge1_scores):.4f}")
    print(f"Average ROUGE-2: {mean(rouge2_scores):.4f}")
    print(f"Average ROUGE-L: {mean(rougeL_scores):.4f}")


if __name__ == "__main__":
    reference_file = "data/references.json"
    prediction_file = "data/predictions.json"

    evaluate_rouge(reference_file, prediction_file)