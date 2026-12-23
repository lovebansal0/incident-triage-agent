"""Where the committed results have been reproduced, and so where reproducing them is a fair test.

Every combination below gave exactly the committed numbers for all thirteen experiments:

    Python 3.13   numpy 2.1.0   scikit-learn 1.5.2
    Python 3.13   numpy 2.5.3   scikit-learn 1.9.1     (the committed run)
    Python 3.13   numpy 2.5.5   scikit-learn 1.10.0
    Python 3.11   numpy 2.4.6   scikit-learn 1.9.1

Inside these version ranges, on the same platform, the reproduction tests run and must
pass. Anywhere else they are skipped instead of failed: another linear-algebra library or a
later release may change a float in its last decimals without anything being wrong.
"""
import numpy as np
import sklearn

from triage.experiments import environment

CHECKED = {"numpy": ((2, 1), (2, 5)), "scikit-learn": ((1, 5), (1, 10))}       # lowest and highest (major, minor)


def minor(version: str) -> tuple[int, int]:
    major, minor_part = version.split(".")[:2]
    return int(major), int(minor_part)


def reason_to_skip(platform: str) -> str | None:
    """None if the committed results should reproduce exactly here; otherwise why they may not."""
    if platform != environment():
        return f"the committed results were produced on {platform}, this is {environment()}"
    installed = {"numpy": np.__version__, "scikit-learn": sklearn.__version__}
    for name, (lowest, highest) in CHECKED.items():
        if not lowest <= minor(installed[name]) <= highest:
            return f"{name} {installed[name]} is outside the versions the committed results were checked with"
    return None
