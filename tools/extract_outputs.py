"""Extract result tables (CSV) and figures (PNG) that are stored inside the executed notebooks."""
import json, base64, re, sys, io
from pathlib import Path
import pandas as pd

def slug(s, n=48):
    s = re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_').lower()
    return s[:n] or 'output'

def extract(nb_path, tag, out_dir):
    out = Path(out_dir); (out/'tables').mkdir(parents=True, exist_ok=True); (out/'figures').mkdir(parents=True, exist_ok=True)
    nb = json.load(open(nb_path)); head = ''; tables = []; figs = []
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'markdown':
            m = re.search(r'^#+\s*(.+)$', ''.join(c['source']), re.M)
            if m: head = m.group(1)
            continue
        k = 0
        for o in c.get('outputs', []):
            d = o.get('data', {})
            if 'text/html' in d and '<table' in ''.join(d['text/html']):
                try:
                    dfs = pd.read_html(io.StringIO(''.join(d['text/html'])), index_col=0)
                    for df in dfs:
                        df.index.name = None
                        name = f"{tag}_cell{i:02d}_{k}_{slug(head)}.csv"
                        df.to_csv(out/'tables'/name); tables.append((name, df.shape, head)); k += 1
                except Exception as e:
                    print('skip html table', tag, i, e)
            if 'image/png' in d:
                name = f"{tag}_cell{i:02d}_{k}_{slug(head)}.png"
                (out/'figures'/name).write_bytes(base64.b64decode(d['image/png'])); figs.append((name, head)); k += 1
    return tables, figs

if __name__ == '__main__':
    nb_path, tag, out_dir = sys.argv[1:4]
    t, f = extract(nb_path, tag, out_dir)
    print(tag, 'tables', len(t), 'figures', len(f))
    for n, s, h in t: print('  T', n, s)
    for n, h in f: print('  F', n)
