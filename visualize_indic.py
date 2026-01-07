import matplotlib.pyplot as plt
from conllu import parse_incr
from collections import Counter
import os

def get_tag_counts(path):
    tags = []
    with open(path, "r", encoding="utf-8") as f:
        for sent in parse_incr(f):
            tags.extend([t["upos"] for t in sent if isinstance(t["id"], int)])
    return Counter(tags)

# Paths for the test sets
paths = {
    "Hindi": "data/hi_hdtb-ud-test.conllu",
    "Tamil": "data/tamil/ta_ttb-ud-test.conllu",
    "Marathi": "data/marathi/mr_ufal-ud-test.conllu"
}

# Collect and plot
plt.figure(figsize=(12, 6))
for lang, path in paths.items():
    if os.path.exists(path):
        counts = get_tag_counts(path)
        # Normalize to percentages for fair comparison
        total = sum(counts.values())
        labels = sorted(counts.keys())
        values = [counts[l]/total * 100 for l in labels]
        plt.plot(labels, values, marker='o', label=lang)

plt.title("POS Tag Distribution: Hindi vs. Tamil vs. Marathi")
plt.ylabel("Frequency (%)")
plt.xticks(rotation=45)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("indic_pos_distribution.png")
print("✅ Visualization saved as indic_pos_distribution.png")