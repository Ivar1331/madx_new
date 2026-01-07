from conllu import parse_incr
import os

def count_sentences(file_path):
    if not os.path.exists(file_path):
        return "File not found"
    with open(file_path, "r", encoding="utf-8") as f:
        count = sum(1 for _ in parse_incr(f))
    return count

data_info = {
    "Tamil (TTB)": {
        "Train": "data/tamil/ta_ttb-ud-train.conllu",
        "Val": "data/tamil/ta_ttb-ud-dev.conllu",
        "Test": "data/tamil/ta_ttb-ud-test.conllu"
    },
    "Marathi (UFAL)": {
        "Train": "data/marathi/mr_ufal-ud-train.conllu",
        "Val": "data/marathi/mr_ufal-ud-dev.conllu",
        "Test": "data/marathi/mr_ufal-ud-test.conllu"
    }
}

print(f"{'Language Split':<25} | {'Sentence Count':<15}")
print("-" * 45)

for lang, splits in data_info.items():
    for split_name, path in splits.items():
        count = count_sentences(path)
        print(f"{lang + ' ' + split_name:<25} | {count:<15}")