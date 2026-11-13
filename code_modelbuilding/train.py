import argparse
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

if "torch" in sys.modules:
    raise RuntimeError("Restart the kernel, then run this configuration before importing PyTorch.")

parser = argparse.ArgumentParser()
parser.add_argument("--gpu_id", default="0")
parser.add_argument("--data_dir", default="dataset/final_aggregated")
parser.add_argument("--project_dir", default="sentiment-phrase")
parser.add_argument("--models", nargs="+", default=None,
                    help="Repository ids to train, for example indobenchmark/indobert-base-p1. Defaults to all six.")
args = parser.parse_args()

GPU_ID = args.gpu_id
DATA_DIR = Path(args.data_dir)
PROJECT_DIR = Path(args.project_dir)
SESSION_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID
os.environ["HF_HOME"] = str(PROJECT_DIR / "cache" / "huggingface")
os.environ["XDG_CACHE_HOME"] = str(PROJECT_DIR / "cache" / "xdg")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
PROJECT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [{'repo_id': 'indobenchmark/indobert-lite-base-p1',
  'revision': '5b3f705b18a164b7917e4a94e8ed2cdbdbb8b639',
  'model_type': 'albert'},
 {'repo_id': 'indobenchmark/indobert-lite-base-p2',
  'revision': 'e65a8f16078d5e4622e1df53204c2acd12e3074f',
  'model_type': 'albert'},
 {'repo_id': 'indobenchmark/indobert-base-p1',
  'revision': 'c2cd0b51ddce6580eb35263b39b0a1e5fb0a39e2',
  'model_type': 'bert'},
 {'repo_id': 'indobenchmark/indobert-base-p2',
  'revision': '94b4e0a82081fa57f227fcc2024d1ea89b57ac1f',
  'model_type': 'bert'},
 {'repo_id': 'indobenchmark/indobert-large-p1',
  'revision': 'ee2669aee95421008ad3833c3866c57a006e662d',
  'model_type': 'bert'},
 {'repo_id': 'indobenchmark/indobert-large-p2',
  'revision': None,
  'model_type': 'bert'}]
if args.models is not None:
    unknown = set(args.models) - {spec["repo_id"] for spec in MODELS}
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    MODELS = [spec for spec in MODELS if spec["repo_id"] in args.models]
print(f"Session: {SESSION_ID} | GPU: {GPU_ID} | models: {len(MODELS)}")

# Install the requested versions before importing the training libraries.
import importlib.metadata as metadata
import subprocess

REQUIRED = {
    "simpletransformers": "0.70.8", "transformers": "5.16.1", "torch": "2.11.0",
    "pandas": "2.3.3", "numpy": "2.1.3", "scikit-learn": "1.6.1", "matplotlib": "3.10.0",
    "tokenizers": "0.23.1", "datasets": "4.8.5", "seqeval": "1.2.2",
    "sentencepiece": "0.2.2", "tensorboardX": "2.6.5", "openpyxl": "3.1.5",
}
def installed(package):
    try:
        return metadata.version(package).split("+")[0]
    except metadata.PackageNotFoundError:
        return None

module_names = {"scikit-learn": "sklearn", "simpletransformers": "simpletransformers", "tensorboardX": "tensorboardX"}
changed_loaded = [
    name for name, version in REQUIRED.items()
    if installed(name) != version and module_names.get(name, name) in sys.modules
]
if installed("torch") != REQUIRED["torch"]:
    # Keep Kaggle's existing vision/audio packages compatible when replacing Torch.
    torch_packages = ["torch==2.11.0"]
    if installed("torchvision") is not None:
        torch_packages.append("torchvision==0.26.0")
    if installed("torchaudio") is not None:
        torch_packages.append("torchaudio==2.11.0")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--quiet", "--no-cache-dir",
        *torch_packages, "--index-url", "https://download.pytorch.org/whl/cu128",
    ])
if any(installed(name) != version for name, version in REQUIRED.items()):
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--quiet", "--no-cache-dir",
        *[f"{name}=={version}" for name, version in REQUIRED.items()],
    ])
if changed_loaded:
    raise RuntimeError(f"Updated libraries already loaded in this kernel: {changed_loaded}. Restart the kernel, then run from the top.")
print({name: metadata.version(name) for name in REQUIRED})

import gc
import json
import logging
import platform
import time
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from simpletransformers.ner import NERArgs

if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU accelerator in Kaggle settings, then restart the session.")
for name, version in REQUIRED.items():
    if installed(name) != version:
        raise RuntimeError(f"{name}: expected {version}, found {installed(name)}")
if np.__version__ != REQUIRED["numpy"] or pd.__version__ != REQUIRED["pandas"]:
    raise RuntimeError("Restart the kernel to load the installed NumPy/Pandas versions.")
installed_versions = {name: metadata.version(name) for name in REQUIRED}
print(f"GPU: {torch.cuda.get_device_name(0)} | Torch: {torch.__version__} | CUDA: {torch.version.cuda}")
subprocess.run(["nvidia-smi"], check=True)

"""Load IndoBERT checkpoints with their publisher's WordPiece tokenizer."""

from contextlib import nullcontext
from unittest.mock import patch

from simpletransformers.ner import NERModel
from transformers import BertTokenizer


def load_ner_model(model_type, model_path, **kwargs):
    """Select WordPiece before Simple Transformers constructs a Lite tokenizer.

    Simple Transformers 0.70.8 selects its tokenizer inside NERModel.__init__.
    For IndoBERT Lite, keep AlbertConfig/AlbertForTokenClassification and replace
    only that constructor's tokenizer class. The module binding is restored
    when the constructor exits, including when loading raises an exception.
    """
    context = (
        patch("simpletransformers.ner.ner_model.AlbertTokenizer", BertTokenizer)
        if model_type == "albert"
        else nullcontext()
    )
    with context:
        model = NERModel(model_type, str(model_path), **kwargs)

    if model.config.model_type != model_type:
        raise RuntimeError(f"Expected {model_type} architecture, found {model.config.model_type}")
    if not isinstance(model.tokenizer, BertTokenizer):
        raise RuntimeError("The IndoBERT checkpoint requires BertTokenizer.")
    vocabulary = model.tokenizer.get_vocab()
    if len(vocabulary) < 1000 or max(vocabulary.values()) >= model.config.vocab_size:
        raise RuntimeError("The checkpoint tokenizer vocabulary is missing or incompatible with the model.")
    tokens = model.tokenizer.tokenize("lingkungan udara buruk dan air bersih")
    if not tokens or all(token == model.tokenizer.unk_token for token in tokens):
        raise RuntimeError("Indonesian probe text became only unknown tokens.")
    return model

# Use function to load dataset
def jsonl2dataframe(path):
    """Ubah oesc_sequence menjadi satu baris untuk setiap token."""
    data = pd.read_json(path, lines=True)
    rows = []

    for sentence_id, row in data.iterrows():
        for word, label in row["oesc_sequence"]:
            rows.append([sentence_id, word, label])

    return pd.DataFrame(rows, columns=["sentence_id", "words", "labels"])

def load_datasets(data_dir):
    datasets = {
        "train": jsonl2dataframe(Path(data_dir) / "final_train_masked.jsonl"),
        "valid": jsonl2dataframe(Path(data_dir) / "final_validation_masked.jsonl"),
    }
    print(pd.DataFrame([
        {"split": split, "documents": frame["sentence_id"].nunique(), "tokens": len(frame)}
        for split, frame in datasets.items()
    ]))
    return datasets


def train_one_model(spec, datasets, project_dir, run_id, installed_versions):
    MODEL_ID = spec["repo_id"]
    MODEL_TYPE = spec["model_type"]
    MODEL_SLUG = MODEL_ID.split("/")[-1]
    RUN_ID = run_id
    OUTPUT_DIR = Path(project_dir) / "outputs" / MODEL_SLUG / RUN_ID
    LOG_DIR = Path(project_dir) / "logs" / MODEL_SLUG / RUN_ID
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    data_train = datasets["train"].copy()
    data_validation = datasets["valid"].copy()
    model = None
    try:
        # Configure logging: notebook output and persistent log file.
        log_dir = LOG_DIR
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "training.log"

        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)

        # Avoid duplicate handlers when this cell is run again.
        # Preserve handlers installed by Jupyter or other libraries.
        for handler in list(root_logger.handlers):
            if getattr(handler, "_sentiment_training_handler", False):
                root_logger.removeHandler(handler)
                handler.close()

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        for handler in (
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ):
            handler.setFormatter(formatter)
            handler.setLevel(logging.INFO)
            handler._sentiment_training_handler = True
            root_logger.addHandler(handler)

        logging.getLogger("simpletransformers").setLevel(logging.INFO)
        logging.getLogger("transformers").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logger = logging.getLogger("sentiment_training")
        logger.info("Logging initialized: %s", log_path.resolve())

        # Define hyperparameters to use in training
        model_args = NERArgs()
        model_args.early_stopping_metric_minimize = False
        model_args.early_stopping_metric = "f1_score"
        model_args.labels_list = list(data_train["labels"].unique())
        model_args.no_cache = True
        model_args.use_multiprocessing = False
        model_args.use_multiprocessing_for_evaluation = False
        model_args.overwrite_output_dir = True
        model_args.reprocess_input_data = True
        model_args.evaluate_during_training = True
        model_args.manual_seed = 42
        model_args.train_batch_size = 16
        model_args.eval_batch_size = 16
        model_args.num_train_epochs = 25
        model_args.max_seq_length = 512
        model_args.learning_rate = 3e-5
        model_args.output_dir = str(OUTPUT_DIR)
        model_args.best_model_dir = str(OUTPUT_DIR / "best_model")

        # Logging and validation during training.
        model_args.silent = False
        model_args.logging_steps = 50
        model_args.evaluate_during_training = True
        model_args.evaluate_during_training_steps = 200
        model_args.evaluate_each_epoch = True
        model_args.evaluate_during_training_verbose = True
        model_args.tensorboard_dir = str(log_dir / "tensorboard")

        # Limit disk use: keep best model and the final model only.
        # These settings do not delete checkpoints from previous runs.
        model_args.save_steps = -1
        model_args.save_model_every_epoch = False
        model_args.save_eval_checkpoints = False
        model_args.save_optimizer_and_scheduler = False
        model_args.save_best_model = True
        model_args.fp16 = True
        model_args.n_gpu = 1
        model_args.gradient_accumulation_steps = 1
        model_args.use_early_stopping = False

        logger.info("Model: %s | architecture: %s | revision: %s", MODEL_ID, MODEL_TYPE, spec["revision"])
        model_path = snapshot_download(
            repo_id=MODEL_ID, revision=spec["revision"],
            allow_patterns=[
                "config.json", "pytorch_model.bin", "model.safetensors", "model-*.safetensors",
                "*.safetensors.index.json", "tokenizer*", "special_tokens_map.json", "vocab*",
                "merges.txt", "*.model", "*.spm", "added_tokens.json",
            ],
        )
        model = load_ner_model(
            MODEL_TYPE, model_path, labels=model_args.labels_list,
            args=model_args, use_cuda=True, ignore_mismatched_sizes=True,
        )
        logger.info("Tokenizer: %s | vocabulary: %s", type(model.tokenizer).__name__, len(model.tokenizer))
        run_manifest = {
            "model_id": MODEL_ID, "model_type": MODEL_TYPE, "revision": spec["revision"],
            "run_id": RUN_ID, "python": platform.python_version(), "versions": installed_versions,
            "training_arguments": model_args.get_args_for_saving(),
            "tokenizer_class": type(model.tokenizer).__name__, "tokenizer_vocabulary_size": len(model.tokenizer),
            "status": "initialized",
        }
        (LOG_DIR / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")

        # Train the model with running loss and verbose evaluation output.
        logger.info(
            "Training started | epochs=%s | batch_size=%s | learning_rate=%s | max_seq_length=%s",
            model.args.num_train_epochs,
            model.args.train_batch_size,
            model.args.learning_rate,
            model.args.max_seq_length,
        )
        logger.info(
            "Dataset sizes | train: %s sentences / %s tokens | valid: %s sentences / %s tokens",
            data_train["sentence_id"].nunique(), len(data_train),
            data_validation["sentence_id"].nunique(), len(data_validation),
        )
        logger.info("Labels: %s", model.args.labels_list)
        logger.info("Model device: %s", model.device)
        started_at = time.perf_counter()

        try:
            train_result = model.train_model(
                data_train,
                eval_data=data_validation,
                show_running_loss=True,
                verbose=True,
            )
        except Exception:
            logger.exception("Training failed after %.1f minutes", (time.perf_counter() - started_at) / 60)
            raise
        else:
            logger.info("Training completed in %.1f minutes", (time.perf_counter() - started_at) / 60)
            logger.info("Global optimizer steps: %s", train_result[0])
            logger.info("Best model directory: %s", model.args.best_model_dir)

        run_manifest.update(status="trained", optimizer_steps=int(train_result[0]))
        (LOG_DIR / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")

        # Print training result and save validation history when returned.
        print(train_result)
        global_step, training_details = train_result

        if isinstance(training_details, dict):
            history_df = pd.DataFrame(training_details)
            history_path = log_dir / "training_history.csv"
            history_df.to_csv(history_path, index=False)
            logger.info("Training/validation history saved: %s", history_path.resolve())
            print(history_df.tail(10))
        else:
            logger.info("Training details: %s", training_details)

        print(f"Text log: {log_path.resolve()}")
        print(f"TensorBoard events: {(log_dir / 'tensorboard').resolve()}")

        run_manifest.update(status="completed", best_model=model_args.best_model_dir)
        (LOG_DIR / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
        logger.info("Completed %s | best model: %s", MODEL_ID, model_args.best_model_dir)
    finally:
        model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


DATASETS = load_datasets(DATA_DIR)
for index, spec in enumerate(MODELS, 1):
    print(f"\n{'=' * 70}\nModel {index}/{len(MODELS)}: {spec['repo_id']}\n{'=' * 70}", flush=True)
    train_one_model(spec, DATASETS, PROJECT_DIR, SESSION_ID, installed_versions)
    gc.collect()
    torch.cuda.empty_cache()
