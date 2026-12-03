#!/usr/bin/env python3
"""Usage: python redraw_csv.py FIGURE.csv --out redrawn/"""
from pathlib import Path
import argparse
from plots import draw

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input');p.add_argument('--out',default='redrawn_figures');a=p.parse_args()
    path=Path(a.input)
    paths=sorted(path.glob('fig*.csv')) if path.is_dir() else [path]
    if not paths:raise SystemExit('No figure CSV found')
    for f in paths:
        draw(f,a.out);print('[redrawn]',f.stem)
