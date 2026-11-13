import argparse
import json
from itertools import groupby
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def read_predictions(prediction_path):
    # Predictions are saved as pandas orient="index" JSON: one entry per token.
    with Path(prediction_path).open(encoding="utf-8") as handle:
        saved = json.load(handle)
    return [saved[str(i)] for i in range(len(saved))]


def plot_confusion_matrix(prediction_path, output_dir):
    prediction_path = Path(prediction_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_name = prediction_path.stem.removesuffix("_eval")
    rows = read_predictions(prediction_path)

    documents = []
    for sentence_id, group in groupby(rows, key=lambda row: row["sentence_id"]):
        sentence = list(group)
        documents.append({
            "sentence_id": sentence_id,
            "words": [row["words"] for row in sentence],
            "gold": [row["labels"] for row in sentence],
            "original": [row["labels_predicted"] for row in sentence],
        })
    variants = {model_name: [doc["original"] for doc in documents]}

    gold_bio = [tag for doc in documents for tag in doc["gold"]]
    canonical_labels = [
        "B-Exp_Positive", "I-Exp_Positive",
        "B-Exp_Negative", "I-Exp_Negative",
    ]
    display_names = {
        "B-Exp_Positive": "B-Pos",
        "I-Exp_Positive": "I-Pos",
        "B-Exp_Negative": "B-Neg",
        "I-Exp_Negative": "I-Neg",
    }
    observed_labels = set(gold_bio)
    for name, tags_by_doc in variants.items():
        if len(tags_by_doc) != len(documents):
            raise ValueError(f"{name}: prediction and document counts are not aligned")
        for doc, tags in zip(documents, tags_by_doc):
            if len(tags) != len(doc["gold"]):
                raise ValueError(f"{name}: BIO labels are not aligned for {doc['sentence_id']}")
            observed_labels.update(tags)
    entity_labels = canonical_labels + sorted(observed_labels - set(canonical_labels) - {"O"})
    size = len(entity_labels)
    full_labels = entity_labels + ["Spurious", "Missed"]
    row_names = [display_names.get(tag, tag) for tag in entity_labels] + ["Spurious"]
    column_names = [display_names.get(tag, tag) for tag in entity_labels] + ["Missed"]

    matrices = {}
    for name, tags_by_doc in variants.items():
        predicted_bio = [tag for tags in tags_by_doc for tag in tags]
        active_pairs = [
            (gold, pred) for gold, pred in zip(gold_bio, predicted_bio)
            if gold != "O" or pred != "O"
        ]
        omitted = len(gold_bio) - len(active_pairs)
        mapped_gold = [gold if gold != "O" else "Spurious" for gold, _ in active_pairs]
        mapped_pred = [pred if pred != "O" else "Missed" for _, pred in active_pairs]
        full = confusion_matrix(mapped_gold, mapped_pred, labels=full_labels)
        # Discard the empty Missed row and Spurious column.
        counts = [
            [int(full[row, column]) for column in [*range(size), size + 1]]
            for row in range(size + 1)
        ]
        assert sum(map(sum, counts)) == len(gold_bio) - omitted
        matrices[name] = (counts, omitted)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    max_count = max(1, *(value for counts, _ in matrices.values()
                         for row in counts for value in row))
    for name, (counts, omitted) in matrices.items():
        ax.imshow(counts, cmap="Blues", vmin=0, vmax=max_count)
        for row, values in enumerate(counts):
            for column, value in enumerate(values):
                ax.text(column, row, f"{value:,}", ha="center", va="center",
                        color="white" if value > max_count / 2 else "black")
        ax.set_xticks(range(size + 1))
        ax.set_xticklabels(column_names, rotation=45, ha="right")
        ax.set_yticks(range(size + 1))
        ax.set_yticklabels(row_names)
        ax.set_title(f"{name} (O/O omitted: {omitted:,})")
        ax.set_xlabel("Predicted BIO label / Missed")
        ax.set_ylabel("Gold BIO label / Spurious")
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_confusion_matrix.png")
    plt.close(fig)
    print("Saved:", output_dir / f"{model_name}_confusion_matrix.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="final_evaluation/inference_result")
    parser.add_argument("--output_dir", default="final_evaluation/confusion_matrix")
    args = parser.parse_args()
    for prediction_path in sorted(
        path for path in Path(args.input_dir).iterdir() if path.suffix in (".json", ".jsonl")
    ):
        plot_confusion_matrix(prediction_path, args.output_dir)
