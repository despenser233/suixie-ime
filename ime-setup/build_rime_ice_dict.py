"""Build merged pinyin_simp.dict.yaml from iDvel/rime-ice Chinese dictionaries."""
import argparse
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent / 'rime-ice'
TARGET = ROOT / 'suixie-ime' / 'python' / 'input_methods' / 'suixie' / 'rime_core' / 'data' / 'pinyin_simp.dict.yaml'
BACKUP = SRC_DIR / 'pinyin_simp.dict.yaml.bak'

# Normalize rime-ice nve/lve to nue/lue so existing schema algebra (nue->nve) works for both ue and ve.
_SYL_NORM = {'nve': 'nue', 'lve': 'lue'}


def norm_pinyin(raw):
    parts = [_SYL_NORM.get(s, s) for s in raw.strip().lower().split()]
    return ' '.join(parts)


def parse_dict(path, entries, require_pinyin=True, weight_scale=1.0):
    in_body = False
    added = 0
    with path.open(encoding='utf8') as f:
        for line in f:
            s = line.strip()
            if not in_body:
                if s == '...':
                    in_body = True
                continue
            if not s or s.startswith('#'):
                continue
            cols = s.split('\t')
            word = cols[0].strip()
            if not word:
                continue
            if len(cols) >= 3:
                py = norm_pinyin(cols[1])
                try:
                    weight = int(cols[2])
                except ValueError:
                    weight = 1
            elif len(cols) == 2:
                # Could be word\tpinyin or word\tweight (e.g. tencent.dict.yaml)
                second = cols[1].strip()
                if second.isdigit():
                    if require_pinyin:
                        continue
                    py = ''
                    weight = int(second)
                else:
                    py = norm_pinyin(second)
                    weight = 1
            else:
                continue
            if require_pinyin and not py:
                continue
            if weight_scale != 1.0 and weight > 0:
                weight = max(1, int(weight * weight_scale))
            key = (word, py)
            prev = entries.get(key)
            if prev is None or weight > prev:
                entries[key] = weight
                added += 1
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--with-tencent', action='store_true', help='Include tencent.dict.yaml if present')
    args = ap.parse_args()

    t0 = time.perf_counter()
    if TARGET.exists() and not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
        print(f'Backed up original dict to {BACKUP}')

    entries = {}
    files = ['8105.dict.yaml', 'base.dict.yaml', 'ext.dict.yaml']
    if args.with_tencent:
        files.append('tencent.dict.yaml')

    for name in files:
        p = SRC_DIR / name
        if not p.exists():
            raise SystemExit(f'Missing {p}')
        scale = 0.5 if name == '8105.dict.yaml' else 1.0
        n = parse_dict(p, entries, require_pinyin=(name != 'tencent.dict.yaml'), weight_scale=scale)
        print(f'Loaded {name}: {n} entries')

    # Ensure custom entries from previous upgrades are present.
    for word, py, weight in [('量大管饱', 'liang da guan bao', 500)]:
        key = (word, py)
        if entries.get(key, 0) < weight:
            entries[key] = weight

    # Write sorted by pinyin then descending weight.
    header = (
        '# Rime dictionary\n'
        '# encoding: utf-8\n'
        '# Built from iDvel/rime-ice (8105 + base + ext'
        + (' + tencent' if args.with_tencent else '')
        + ')\n\n'
        '---\n'
        'name: pinyin_simp\n'
        'version: "rime-ice-2026"\n'
        'sort: by_weight\n'
        'use_preset_vocabulary: false\n'
        '...\n\n'
    )
    ordered = sorted(entries.items(), key=lambda kv: (kv[0][1], -kv[1], kv[0][0]))
    tmp = TARGET.with_suffix('.yaml.tmp')
    with tmp.open('w', encoding='utf8', newline='\n') as out:
        out.write(header)
        for (word, py), weight in ordered:
            if py:
                out.write(f'{word}\t{py}\t{weight}\n')
            else:
                out.write(f'{word}\t{weight}\n')
    tmp.replace(TARGET)
    dt = time.perf_counter() - t0
    print(f'Wrote {len(ordered)} unique entries to {TARGET} ({TARGET.stat().st_size/1048576:.2f} MB) in {dt:.2f}s')


if __name__ == '__main__':
    main()
