"""AI4PS companion: replay published statistics or run the western Mars example."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
HELP = """AI4PS | Run from the repository root

Paper statistics (Python 3.9+, no GPU)
  python ai4ps.py replay                 Show the three paper comparisons
  python ai4ps.py replay --strip both    Include both Mars regions
  python ai4ps.py replay --full          Audit the archived outputs (requirements.txt)

Western Mars example (separate environment, see training/README.md)
  python ai4ps.py doctor                 Check preprocessing dependencies
  python ai4ps.py smoke                  Test both detectors on a synthetic rim
  python ai4ps.py plan MODEL             Inspect a profile without data
  python ai4ps.py prepare                Prepare local products under raw/
  python ai4ps.py verify                 Verify prepared inputs and survey geometry
  python ai4ps.py train MODEL            Train unet or dinov3
  python ai4ps.py donors momo            Train the three MOMO donors
  python ai4ps.py target momo            Fit the three MOMO routes
  python ai4ps.py score MODEL            Write scores.csv and summary.json

MODEL: unet, dinov3, momo or a JSON profile. Run an action with --help for options.
"""

def main():
    if not __debug__:
        sys.exit("Run without -O or PYTHONOPTIMIZE. The checks require assertions.")
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(HELP)
        return 0
    if args[0] == "replay":
        script = ROOT / "reproduce.py"
        args = args[1:]
    else:
        script = ROOT / "training" / "ai4ps.py"
    return subprocess.call([sys.executable, "-B", str(script), *args])

if __name__ == "__main__":
    sys.exit(main())
