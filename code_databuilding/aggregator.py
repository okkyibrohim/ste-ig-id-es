from collections import Counter
from statistics import mode
import argparse
from pathlib import Path
import pandas as pd
import json
import re


def read_jsonl ( filename ):
    result = []
    with open ( filename , "r" , encoding ="utf8") as f:
        for line in f.readlines():
            result.append(json.loads(line))
    return result


def get_tags_structured(param):
    if isinstance(param, str):
        param = read_jsonl(param)
    return [[label[2] for label in row["label"]] for row in param]


def get_token_tags(text, label):
    tokens = []
    for match in re.finditer(r"[\w']+|[.,!?;]", text):
        start, end = match.start(), match.end()
        if re.match(r"[\w']", match.group()):
            while end < len(text) and text[end].isspace():
                end += 1
        tokens.append((match.group(), start, end))
    tags = ["O"] * len(tokens)
    for span_start, span_end, sentiment in sorted(label):
        first = True
        for i, (_, start, end) in enumerate(tokens):
            if start < span_end and span_start < end:
                tags[i] = ("B-" if first else "I-") + sentiment
                first = False
    return [token for token, _, _ in tokens], tags


def convert2doclevel(param):
    # tags = get_tags_structured(get_structured(flatten_all(read_jsonl(file_path))))
    tags = get_tags_structured(param)
    majority , majority_mix , mix = [],[],[]
    for tag in tags:
        if tag == []:
            majority.append("NEUTRAL")
            majority_mix.append("NEUTRAL")
            mix.append("NEUTRAL")
        else:
            if Counter(tag)["Exp_Positive"] > Counter(tag)["Exp_Negative"]:
                majority.append("POSITIVE")
                majority_mix.append("POSITIVE")
                if Counter(tag)["Exp_Negative"] == 0:
                    mix.append("POSITIVE")
                else:
                    mix.append("MIXED")
            elif Counter(tag)["Exp_Positive"] < Counter(tag)["Exp_Negative"]:
                majority.append("NEGATIVE")
                majority_mix.append("NEGATIVE")
                if Counter(tag)["Exp_Positive"] == 0:
                    mix.append("NEGATIVE")
                else:
                    mix.append("MIXED")
            else:
                majority.append("NEUTRAL")
                majority_mix.append("MIXED")
                mix.append("MIXED")
    return pd.DataFrame({"majority": majority, "majority_mix": majority_mix, "mix": mix})


def determine_majority ( row ):
    labels = [row['majority_1'], row['majority_2'], row['majority_3']]
    label_counts = {label: labels.count(label) for label in set(labels)}
    max_count = max(label_counts.values())
    majority_labels = [label for label , count in label_counts.items() if count == max_count]

    if len(majority_labels) == 1:
        return majority_labels[0]
    else:
        return "DELETED"


# Function for MVTokenCOR
def tagsaggregator_MVTokenCor(tags_ann_1 ,tags_ann_2 ,tags_ann_3):
    aggregated = []
    for i in range(0,len(tags_ann_1)):
        aggregated_single_sentence = []
        prev_aggregated_token = "O"
        tag_single_sentence_ann1 , tag_single_sentence_ann2 , tag_single_sentence_ann3 = tags_ann_1[i], tags_ann_2[i], tags_ann_3[i]
        for j in range(0,len(tags_ann_1[i])):
            modus = mode([tag_single_sentence_ann1[j], tag_single_sentence_ann2[j], tag_single_sentence_ann3[j]])
            if [tag_single_sentence_ann1[j], tag_single_sentence_ann2[j], tag_single_sentence_ann3[j]].count(modus) == 1:
                modus = "O"
                aggregated_single_sentence.append(modus)
            else:
                if "I-" in modus and prev_aggregated_token == "O":
                    modus = re.sub("I-","B-",modus)
                aggregated_single_sentence.append(modus)
            prev_aggregated_token = modus
        aggregated.append(aggregated_single_sentence)
    return aggregated


def generate_oesc_jsonl2(df, col1 , col2 , jsonl_filename):
    """
    This function processes the given dataframe to generate 'oesc_sequence' and
    'oesc_tuple'
    and saves the result into a JSONL file.

    Args:
    df (pd.DataFrame): Input dataframe consist colum of 'sentence_id', col1
    representing token column , and col2 representing column related to token label.
    jsonl_filename (str): Filename to save the JSONL output.

    Returns:
    List of dictionaries containing 'oesc_sequence' and 'oesc_tuple '.
    """

    # 1. Preliminary processing for consecutive I- without preceded B-

    # 2. Generate variable y (oesc_sequence)
    df['pair'] = df.apply(lambda x: [x[col1], x[col2]], axis=1)
    df_grouped_y = df.groupby('sentence_id')['pair'].apply(list).reset_index()
    y = df_grouped_y['pair'].tolist()

    # 3. Generate variable z (oesc_tuple)
    df['combined'] = df.apply(lambda x: [] if x[col2] == 'O' else [x[col1], x[col2]], axis =1)

    def combine_sequences(combined_list):
        sequences = []
        current_tokens = []
        entity_type = None

        for i, pair in enumerate(combined_list):
            if not pair:
                # If the pair is empty (label 'O'), finalize any ongoing sequence
                if current_tokens and entity_type:
                    sequences.append([' '.join(current_tokens), entity_type])
                current_tokens = []
                entity_type = None
                continue

            token , col2_value = pair

            # Start a new sequence with 'B-'
            if col2_value.startswith('B-'):
                # Finalize any previous sequence
                if current_tokens and entity_type:
                    sequences.append([' '.join(current_tokens), entity_type])
                current_tokens = [token]
                entity_type = col2_value.split('-')[1] # Extract entity type
            elif col2_value.startswith('I-'):
                # Handle I-XXX tokens
                if entity_type and col2_value.endswith(entity_type):
                    # If continuing an existing sequence:
                    current_tokens.append(token)
                else:
                    # Start a new sequence for isolated or unmatched I-XXX
                    if current_tokens and entity_type:
                        sequences.append([' '.join(current_tokens), entity_type])
                    current_tokens = [token]
                    entity_type = col2_value.split('-')[1]
            else:
                # Finalize any ongoing sequence and reset
                if current_tokens and entity_type:
                    sequences.append([' '.join(current_tokens), entity_type])
                current_tokens = []
                entity_type = None

        # Finalize the last sequence if it exists
        if current_tokens and entity_type:
            sequences.append([' '.join(current_tokens), entity_type])

        return sequences

    df_grouped_z = df.groupby('sentence_id')['combined'].apply(lambda x: combine_sequences (x. tolist () )). reset_index ()
    z = df_grouped_z['combined'].tolist()

    # 4. Combine y and z based on index and save into jsonl format
    jsonl_data = []
    for i in range(len(y)):
        entry = {
            "oesc_tuple": z[i],
            "oesc_sequence": y[i]
        }
        jsonl_data.append(entry)

    # 5. Save to JSONL format
    with open(jsonl_filename , 'w') as f:
        for entry in jsonl_data:
            f.write(json.dumps(entry) + '\n')

    # return jsonl_data


def build_aggregated(ann_1_path, ann_2_path, ann_3_path, output_path):
    ann_1 = read_jsonl(ann_1_path)
    ann_2 = read_jsonl(ann_2_path)
    ann_3 = read_jsonl(ann_3_path)

    tokens = [get_token_tags(row["text"], row["label"])[0] for row in ann_1]
    tags_ann_1 = [get_token_tags(row["text"], row["label"])[1] for row in ann_1]
    tags_ann_2 = [get_token_tags(row["text"], row["label"])[1] for row in ann_2]
    tags_ann_3 = [get_token_tags(row["text"], row["label"])[1] for row in ann_3]

    aggregated = tagsaggregator_MVTokenCor(tags_ann_1 ,tags_ann_2 ,tags_ann_3)

    df = pd.DataFrame([[i, token, tag] for i in range(len(tokens)) for token, tag in zip(tokens[i], aggregated[i])],
                      columns=["sentence_id", "words", "labels"])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    generate_oesc_jsonl2(df, "words", "labels", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann_1", default="dataset/each_annotator/ann_1_masked.jsonl")
    parser.add_argument("--ann_2", default="dataset/each_annotator/ann_2_masked.jsonl")
    parser.add_argument("--ann_3", default="dataset/each_annotator/ann_3_masked.jsonl")
    parser.add_argument("--output", default="full_aggregated.jsonl")
    args = parser.parse_args()
    build_aggregated(args.ann_1, args.ann_2, args.ann_3, args.output)
