"""Repeatable dictionary upgrade: merge rime-frost (lite10) and missing AI terms into pinyin_simp.dict.yaml."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TARGET = ROOT / "suixie-ime" / "python" / "input_methods" / "suixie" / "rime_core" / "data" / "pinyin_simp.dict.yaml"
BACKUP = HERE / "pinyin_simp.dict.yaml.orig"
FROST = HERE / "frost-base.yaml"

EXTRA_ENTRIES = [
    ("大语言模型", "da yu yan mo xing", "2400"),
    ("在学习", "zai xue xi", "600"),
    ("量大管饱", "liang da guan bao", "410"),
    ("LoRA", "lora", "2400"),
    ("lora", "lora", "2000"),
]


def main():
    if not BACKUP.exists():
        BACKUP.write_bytes(TARGET.read_bytes())
        print(f"Backed up original dictionary to {BACKUP}")

    orig_text = BACKUP.read_text(encoding="utf8")
    if not orig_text.endswith("\n"):
        orig_text += "\n"
    known = {line.split("\t")[0] for line in orig_text.splitlines() if "\t" in line}

    extra_lines = []
    for word, pinyin, weight in EXTRA_ENTRIES:
        if word not in known:
            known.add(word)
            extra_lines.append(f"{word}\t{pinyin}\t{weight}\n")

    frost_lines = []
    with FROST.open(encoding="utf8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if (
                len(parts) != 3
                or not parts[0]
                or parts[0][0] == "#"
                or parts[0] in known
                or not parts[2].isdigit()
                or int(parts[2]) < 10
            ):
                continue
            if not parts[1].replace(" ", "").isalpha() or not parts[1].isascii():
                continue
            frost_lines.append("\t".join(parts) + "\n")

    header_comment = (
        "\n# --- Merged vocabulary (lite10, weight >= 10) ---\n"
        "# Source: rime-frost (https://github.com/gaboolic/rime-frost), license & attribution preserved.\n"
    )
    with TARGET.open("w", encoding="utf8", newline="\n") as out:
        out.write(orig_text)
        if extra_lines:
            out.write("\n# --- Supplemental AI vocabulary ---\n")
            out.writelines(extra_lines)
        out.write(header_comment)
        out.writelines(frost_lines)

    print(f"Upgraded {TARGET}: +{len(extra_lines)} supplemental, +{len(frost_lines)} frost lite10 entries")


if __name__ == "__main__":
    main()
