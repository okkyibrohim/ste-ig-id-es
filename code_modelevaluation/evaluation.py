import argparse
import json
import string
from itertools import groupby
from pathlib import Path

from sklearn.metrics import precision_recall_fscore_support


def combine_sequences(combined_list):
    sequences = []
    current_tokens = []
    entity_type = None

    for i, pair in enumerate(combined_list):
        if not pair:
            if current_tokens and entity_type:
                sequences.append([" ".join(current_tokens), entity_type])
            current_tokens = []
            entity_type = None
            continue

        token, col2_value = pair

        if col2_value.startswith("B-"):
            if current_tokens and entity_type:
                sequences.append([" ".join(current_tokens), entity_type])
            current_tokens = [token]
            entity_type = col2_value.split("-")[1]
        elif col2_value.startswith("I-"):
            if entity_type and col2_value.endswith(entity_type):
                current_tokens.append(token)
            else:
                if current_tokens and entity_type:
                    sequences.append([" ".join(current_tokens), entity_type])
                current_tokens = [token]
                entity_type = col2_value.split("-")[1]
        else:
            if current_tokens and entity_type:
                sequences.append([" ".join(current_tokens), entity_type])
            current_tokens = []
            entity_type = None

    if current_tokens and entity_type:
        sequences.append([" ".join(current_tokens), entity_type])

    return sequences


def singgle_evaluation_strict(oesc_tuple, oesc_tuple_predicted):
    num_pred = len(oesc_tuple_predicted)
    num_gold = len(oesc_tuple)
    num_correct = 0
    for tuple in oesc_tuple_predicted:
        if tuple in oesc_tuple:
            num_correct += 1
    return num_correct, num_pred, num_gold


def remove_punctuation(text):
    return text.translate(str.maketrans("", "", string.punctuation))


def check_subset(str_1, str_2):
    clean_str_1 = remove_punctuation(str_1.lower())
    clean_str_2 = remove_punctuation(str_2.lower())
    set_str1 = set(clean_str_1.split())
    set_str2 = set(clean_str_2.split())
    intersection = set_str1.intersection(set_str2)
    return len(intersection) > 0


def singgle_evaluation_soft(oesc_tuple, oesc_tuple_predicted):
    num_pred = len(oesc_tuple_predicted)
    num_gold = len(oesc_tuple)
    if (oesc_tuple == [] and oesc_tuple_predicted != []) or (
        oesc_tuple != [] and oesc_tuple_predicted == []
    ):
        num_correct = 0
    elif oesc_tuple == oesc_tuple_predicted:
        num_correct = num_gold
        if num_correct == 0 and num_gold == 0:
            num_pred = 1
            num_gold = 1
            num_correct = 1
    else:
        num_correct = 0
        for tuple in oesc_tuple_predicted:
            for tuple_act in oesc_tuple:
                if tuple[1] == tuple_act[1]:
                    if check_subset(tuple[0], tuple_act[0]):
                        num_correct += 1
    return num_correct, num_pred, num_gold


def safe_divide(numerator, denominator):
    if numerator == 0 or denominator == 0:
        return 0
    return numerator / denominator


def single_file_evaluation_2(list_actual, list_predicted, mode="strict"):
    final_num_pred, final_num_gold, final_num_correct = 0, 0, 0
    for i in range(len(list_actual)):
        if mode == "strict":
            num_correct, num_pred, num_gold = singgle_evaluation_strict(
                list_actual[i].get("oesc_tuple"), list_predicted[i].get("oesc_tuple")
            )
        elif mode == "soft":
            num_correct, num_pred, num_gold = singgle_evaluation_soft(
                list_actual[i].get("oesc_tuple"), list_predicted[i].get("oesc_tuple")
            )
        final_num_pred += num_pred
        final_num_gold += num_gold
        final_num_correct += num_correct
    rec = safe_divide(final_num_correct, final_num_gold)
    prec = safe_divide(final_num_correct, final_num_pred)
    f1 = safe_divide((2 * rec * prec), (rec + prec))
    return rec, prec, f1


def read_predictions(prediction_path):
    # Predictions are saved as pandas orient="index" JSON: one entry per token.
    with Path(prediction_path).open(encoding="utf-8") as file:
        saved = json.load(file)
    return [saved[str(i)] for i in range(len(saved))]


def evaluate_file(prediction_path):
    rows = read_predictions(prediction_path)

    list_actual = []
    list_predicted = []
    for sentence_id, group in groupby(rows, key=lambda row: row["sentence_id"]):
        sentence = list(group)
        actual_pairs = [
            [row["words"], row["labels"]] if row["labels"] != "O" else [] for row in sentence
        ]
        predicted_pairs = [
            [row["words"], row["labels_predicted"]] if row["labels_predicted"] != "O" else []
            for row in sentence
        ]
        list_actual.append({"oesc_tuple": combine_sequences(actual_pairs)})
        list_predicted.append({"oesc_tuple": combine_sequences(predicted_pairs)})

    print(f"\nFile: {prediction_path}")
    print(f"Documents: {len(list_actual)}")
    print(f"{'Thesis scorer':<13} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for mode in ("strict", "soft"):
        recall, precision, f1 = single_file_evaluation_2(list_actual, list_predicted, mode=mode)
        print(f"{mode:<13} {precision:10.6f} {recall:10.6f} {f1:10.6f}")

    # Macro averages across the two sentiment types. Keep the appendix matching
    # functions intact; scikit-learn computes P/R/F1 from their class-level counts.
    # A document with no phrases of a given class contributes no examples for that
    # class. In particular, the soft evaluator's both-empty credit has no class.
    sentiment_types = ("Exp_Positive", "Exp_Negative")
    print("\nMacro average across Exp_Positive and Exp_Negative (scikit-learn):")
    print(f"{'Mode':<13} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for mode, scorer in (
        ("strict", singgle_evaluation_strict),
        ("soft", singgle_evaluation_soft),
    ):
        y_true, y_pred, weights = [], [], []
        for sentiment in sentiment_types:
            correct = predicted = gold = 0
            for actual_doc, predicted_doc in zip(list_actual, list_predicted):
                actual_tuples = [
                    item for item in actual_doc["oesc_tuple"] if item[1] == sentiment
                ]
                predicted_tuples = [
                    item for item in predicted_doc["oesc_tuple"] if item[1] == sentiment
                ]
                if not actual_tuples and not predicted_tuples:
                    continue
                doc_correct, doc_predicted, doc_gold = scorer(
                    actual_tuples, predicted_tuples
                )
                correct += doc_correct
                predicted += doc_predicted
                gold += doc_gold

            if correct > min(predicted, gold):
                raise ValueError(
                    f"The thesis {mode} scorer counted {correct} matches for "
                    f"{sentiment}, but there are only {predicted} predictions and "
                    f"{gold} gold phrases. These many-to-many counts cannot be "
                    "represented as a scikit-learn confusion matrix."
                )

            # Three weighted examples encode TP, FN and FP for this sentiment.
            y_true.extend((sentiment, sentiment, "NONE"))
            y_pred.extend((sentiment, "NONE", sentiment))
            weights.extend((correct, gold - correct, predicted - correct))

        per_class = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=sentiment_types,
            average=None,
            sample_weight=weights,
            zero_division=0,
        )
        macro = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=sentiment_types,
            average="macro",
            sample_weight=weights,
            zero_division=0,
        )
        print(f"{mode:<13} {macro[0]:10.6f} {macro[1]:10.6f} {macro[2]:10.6f}")
        for index, sentiment in enumerate(sentiment_types):
            print(
                f"  {sentiment:<11} {per_class[0][index]:10.6f} "
                f"{per_class[1][index]:10.6f} {per_class[2][index]:10.6f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="final_evaluation/inference_result")
    args = parser.parse_args()
    for prediction_path in sorted(
        path for path in Path(args.input_dir).iterdir() if path.suffix in (".json", ".jsonl")
    ):
        evaluate_file(prediction_path)
