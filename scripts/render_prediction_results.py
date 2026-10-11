"""Create labeled prediction figures and a GIF from a completed local evaluation."""

import argparse
from pathlib import Path

from recoverlab.prediction_visuals import render_prediction_results

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
print(render_prediction_results(args.run, args.output))
