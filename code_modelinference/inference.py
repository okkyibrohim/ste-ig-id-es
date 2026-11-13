import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from contextlib import nullcontext
from unittest.mock import patch
from simpletransformers.ner import NERModel
from transformers import BertTokenizer


def find_checkpoint(model_root):
    model_root = Path(model_root)
    if not model_root.is_dir():
        raise FileNotFoundError(f"Model upload folder not found: {model_root}")

    # Transformers needs the directory containing config.json and model weights.
    weight_names = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    model_directories = sorted({
        weight_file.parent
        for weight_name in weight_names
        for weight_file in model_root.rglob(weight_name)
        if (weight_file.parent / "config.json").is_file()
    })

    if not model_directories:
        visible_files = [
            str(path.relative_to(model_root))
            for path in model_root.rglob("*")
            if path.is_file()
        ][:30]
        raise FileNotFoundError(
            f"No Hugging Face checkpoint found under {model_root}. "
            "Upload the entire best_model folder, including config.json, model weights, "
            f"and tokenizer files. First files found: {visible_files}"
        )
    # A training output folder holds both the final model and best_model.
    best_model_directories = [path for path in model_directories if path.name == "best_model"]
    if len(model_directories) > 1 and len(best_model_directories) == 1:
        model_directories = best_model_directories
    if len(model_directories) > 1:
        raise ValueError(
            "Multiple checkpoints found. Set --model_dir to the specific version "
            f"or best_model folder you want to evaluate: {model_directories}"
        )
    return model_directories[0]


def validate_checkpoint(best_model_dir):
    # Validate the exact training artifacts before loading any weights.
    with (best_model_dir / "config.json").open(encoding="utf-8") as file:
        checkpoint_config = json.load(file)

    issues = []
    model_args_path = best_model_dir / "model_args.json"
    if not model_args_path.is_file():
        issues.append(
            "model_args.json is missing; SimpleTransformers otherwise uses its "
            "nine generic NER labels instead of the five training labels"
        )
    else:
        with model_args_path.open(encoding="utf-8") as file:
            saved_model_args = json.load(file)
        saved_labels = saved_model_args.get("labels_list", [])
        expected_labels = {
            "O", "B-Exp_Positive", "I-Exp_Positive",
            "B-Exp_Negative", "I-Exp_Negative",
        }
        print("Saved label order:", saved_labels)
        if len(saved_labels) != 5 or set(saved_labels) != expected_labels:
            issues.append(f"model_args.json has unexpected labels: {saved_labels}")

    layers = checkpoint_config.get("num_hidden_layers")
    hidden_size = checkpoint_config.get("hidden_size")
    print(f"Checkpoint config: {layers} layers, hidden size {hidden_size}")

    if issues:
        raise ValueError(
            "The uploaded checkpoint files do not match the training run:\n- "
            + "\n- ".join(issues)
            + "\nRe-upload the complete best_model "
            "folder from the training run. Do not use ignore_mismatched_sizes=True "
            "for evaluation, because it would reinitialize weights."
        )


def load_test_data(test_jsonl):
    # Same JSONL-to-token-row conversion used in rerun-sentiment-phrase.ipynb.
    test_records = pd.read_json(test_jsonl, lines=True)
    if "oesc_sequence" not in test_records.columns:
        raise ValueError(f"{test_jsonl} has no oesc_sequence column.")

    token_rows = []
    for sentence_id, row in test_records.iterrows():
        for word, label in row["oesc_sequence"]:
            token_rows.append([sentence_id, word, label])

    data_test = pd.DataFrame(token_rows, columns=["sentence_id", "words", "labels"])
    print(f"Test records: {len(test_records)}; token rows: {len(data_test)}")
    if data_test.empty:
        raise ValueError("The selected test set has no tokens.")
    return data_test


def run_inference(model_dir, model_type, test_jsonl, output_json):
    test_jsonl = Path(test_jsonl)
    output_json = Path(output_json)
    if not test_jsonl.is_file():
        raise FileNotFoundError(f"Test JSONL not found: {test_jsonl}")

    best_model_dir = find_checkpoint(model_dir)
    print("Checkpoint:", best_model_dir)
    print("Test:", test_jsonl.resolve())
    validate_checkpoint(best_model_dir)

    if not torch.cuda.is_available():
        raise RuntimeError("A GPU is required for this notebook. Enable a GPU accelerator before inference.")
    print("GPU:", torch.cuda.get_device_name(0))

    data_test = load_test_data(test_jsonl)

    # Same best-model loading and test inference call as the training notebook.
    context = (
        patch("simpletransformers.ner.ner_model.AlbertTokenizer", BertTokenizer)
        if model_type == "albert"
        else nullcontext()
    )
    with context:
        best_model = NERModel(model_type, str(best_model_dir), use_cuda=True)
    result_test, _, y_pred_test = best_model.eval_model(data_test, verbose=True)
    print("SimpleTransformers exact BIO evaluation:", result_test)

    # Check sentence-by-sentence alignment before attaching predictions.
    sentence_groups = list(data_test.groupby("sentence_id", sort=False))
    if len(sentence_groups) != len(y_pred_test):
        raise ValueError(
            f"Model returned {len(y_pred_test)} sentences, but the test data has "
            f"{len(sentence_groups)}. Check truncation and input ordering."
        )

    for sentence_index, ((sentence_id, sentence), predicted_labels) in enumerate(
        zip(sentence_groups, y_pred_test)
    ):
        if len(sentence) != len(predicted_labels):
            raise ValueError(
                f"Sentence {sentence_index} (id {sentence_id}) has {len(sentence)} tokens "
                f"but {len(predicted_labels)} predictions. Check max_seq_length/truncation."
            )

    data_test["labels_predicted"] = [
        label for sentence_predictions in y_pred_test for label in sentence_predictions
    ]
    print("Aligned predictions:", len(data_test))

    # Save the same pandas orient="index" format expected by the evaluator script.
    output_json.parent.mkdir(parents=True, exist_ok=True)
    data_test.to_json(output_json, orient="index", force_ascii=False)
    print("Saved predictions:", output_json.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True,
                        help="Folder holding the trained checkpoint, for example "
                             "sentiment-phrase/outputs/indobert-large-p2/<run_id>/best_model")
    parser.add_argument("--model_type", required=True, choices=["bert", "albert"])
    parser.add_argument("--test", default="dataset/final_aggregated/final_test_masked.jsonl")
    parser.add_argument("--output", required=True,
                        help="For example final_evaluation/inference_result/indobert_large_p2_eval.jsonl")
    args = parser.parse_args()
    run_inference(args.model_dir, args.model_type, args.test, args.output)
