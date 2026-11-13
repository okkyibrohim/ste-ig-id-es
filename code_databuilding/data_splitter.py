from sklearn.model_selection import train_test_split
from pathlib import Path
import argparse
import pandas as pd


def split_data(input_path, output_dir, test_size=0.2, validation_size=0.2, random_state=42):
    data = pd.read_json(input_path, lines=True)

    ## Split data to train , val , and test data
    X , X_test = train_test_split ( data , test_size = test_size , random_state = random_state)

    X_train , X_val = train_test_split ( X , test_size = validation_size , random_state = random_state)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train.to_json(output_dir / "final_train.jsonl", orient="records", lines=True, force_ascii=False)
    X_val.to_json(output_dir / "final_validation.jsonl", orient="records", lines=True, force_ascii=False)
    X_test.to_json(output_dir / "final_test.jsonl", orient="records", lines=True, force_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="full_aggregated.jsonl")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--validation_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()
    split_data(args.input, args.output_dir, args.test_size, args.validation_size, args.random_state)
