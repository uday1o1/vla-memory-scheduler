"""Checks that every number in README.md is computed, not typed.

  python paper/check_readme.py          every number check
  python paper/check_readme.py --final  also refuses PENDING placeholders

Each number in the README's prose and tables must be one that
paper/make_numbers.py writes to numbers.tex from the experiment logs, or a
design or setup constant on the allow-list below. Code spans and blocks
(commands, file names, commits), link targets, GPU and model names, driver,
PCIe and software versions, figure, table and section labels, bibliographic
fields and the affiliation header on line 3 are not numbers in this sense and
are removed first. Exits non-zero
on failure.
"""
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
README = PAPER.parent / "README.md"

# Design and setup constants: residency levels and layer counts, the model's
# weight size, the tenant's demand levels, card sizes and the margin in GB, calls per run and per phase,
# repetitions, clips and processes, the duty cycle, the deadline factor and the
# rescoring deadlines and their step, and the levels counted from K=2 to 33.
ALLOWED = {
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "10", "11", "12", "14", "16", "17",
    "18", "22", "24", "32", "33", "36", "48", "70", "1.00", "1.15", "1.30", "1.40",
    "1.50", "0.005",
}
STRIP = [
    r"```.*?```",                                   # code blocks
    r"`[^`]*`",                                     # code spans
    r"\]\([^)]*\)",                                 # link targets
    r"RTX \d{4}( Ti)?",
    r"driver \d+(\.\d+)+", r"PCIe \d\.\d( x\d+)?",
    r"Python \d+\.\d+", r"scipy \d+\.\d+",
    r"Alpamayo-R1-10B",
    r"Figs?\. \d[a-z]?( and \d)?", r"Tables? [IVX]+", r"Sections? [IVX]+-[A-Z](, [IVX]+-[A-Z])*",
    r"Section [IVX]+\b",
    r"arXiv:\d+\.\d+", r"DOI \S+", r"pp\. \d+-\d+", r"RTCSA \d{4}", r", \d{4}\.",
]


def macro_numbers() -> set:
    text = (PAPER / "numbers.tex").read_text()
    values = re.sub(r"\\newcommand\{\\[A-Za-z]+\}", " ", text)
    return set(re.findall(r"\d+(?:\.\d+)?", values))


def main(final: bool) -> bool:
    lines = README.read_text().splitlines()
    body = "\n".join(lines[:2] + lines[3:])
    for pattern in STRIP:
        body = re.sub(pattern, " ", body, flags=re.S)
    known = macro_numbers() | ALLOWED
    failures = []
    for i, line in enumerate(body.splitlines(), 1):
        for num in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.]*\d)", line):
            if num not in known:
                failures.append(f"'{num}' in: {line.strip()[:100]}")
    pending = re.findall(r"PENDING_\w+", README.read_text())
    if final and pending:
        failures.append(f"placeholders left: {sorted(set(pending))}")
    for f in failures:
        print("FAIL", f)
    print(f"\n{'README CHECK PASSES' if not failures else f'{len(failures)} FAILURE(S)'}"
          f" ({'final' if final else 'draft'} mode"
          f"{f', {len(set(pending))} placeholder(s) left' if pending and not final else ''})")
    return not failures


if __name__ == "__main__":
    sys.exit(0 if main("--final" in sys.argv) else 1)
