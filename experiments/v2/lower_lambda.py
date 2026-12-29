"""Matched E5 lambda study. Apply settings in spawned workers as well."""
import sys
from resume_e5 import FreshCategorical, distributions, study


def configure():
    distributions.MaskableCategorical = FreshCategorical
    study.TARGETS = (100000, 250000)


if __name__ in ("__main__", "__mp_main__"):
    configure()

if __name__ == "__main__":
    if "-h" in sys.argv or "--help" in sys.argv:
        study.main()
    if "--lam" not in sys.argv or float(sys.argv[sys.argv.index("--lam")+1]) not in (.90,.85,.80,.70,.60,.50,.30):
        raise SystemExit("Specify --lam 0.90, 0.85, 0.80, 0.70, 0.60, 0.50 or 0.30")
    study.main()
