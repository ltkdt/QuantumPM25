"""Thin entry point for redrawing saved CSV exports; no training dependencies."""
import sys
from make_paper_figures import main

if __name__=='__main__':
    if len(sys.argv)<2:
        raise SystemExit('Usage: python redraw_figures.py EXPORTED_FOLDER --out NEW_FOLDER [--figure fig09_scatter_test]')
    main(['--redraw',sys.argv[1],*sys.argv[2:]])
