"""Use the unchanged starter classifier with datasets kept outside checkout."""
import argparse
import sys
from pathlib import Path
import common

def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--root",type=Path,required=True)
    a,remaining=p.parse_known_args()
    common.ROOT=a.root.resolve()
    import run_classifier
    sys.argv=[str(Path(run_classifier.__file__).resolve()),*remaining]
    run_classifier.main()

if __name__=="__main__":
    main()
