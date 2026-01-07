from conllu import parse_incr

def extract_text(conllu_path, output_path):
    with open(conllu_path, "r", encoding="utf-8") as f_in, open(output_path, "w", encoding="utf-8") as f_out:
        for sent in parse_incr(f_in):
            words = [t["form"] for t in sent if isinstance(t["id"], int)]
            f_out.write(" ".join(words) + "\n")

# Process Tamil
extract_text("data/tamil/ta_ttb-ud-train.conllu", "data/tamil/train_ta.txt")
extract_text("data/tamil/ta_ttb-ud-dev.conllu", "data/tamil/dev_ta.txt")

# Process Marathi
extract_text("data/marathi/mr_ufal-ud-train.conllu", "data/marathi/train_mr.txt")
extract_text("data/marathi/mr_ufal-ud-dev.conllu", "data/marathi/dev_mr.txt")

print("✅ MLM training files generated for Tamil and Marathi.")