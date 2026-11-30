"""Primary PNAS PGR entry point; train uses push-forward, without PDE refinement."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pgr.cli import main

if __name__ == '__main__':
    main()
