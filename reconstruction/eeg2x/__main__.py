"""Entry point for ``python -m eeg2x``."""
import sys

from eeg2x.cli import main

if __name__ == "__main__":
    sys.exit(main())
