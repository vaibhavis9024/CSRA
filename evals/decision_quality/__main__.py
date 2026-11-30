"""Module entry point for `python -m evals.decision_quality`."""

from __future__ import annotations

import sys

from evals.decision_quality.runner import main

if __name__ == "__main__":
    sys.exit(main())
