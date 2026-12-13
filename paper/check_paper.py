"""Checks the paper sources and PDF. Exits non-zero on any failure.

  python paper/check_paper.py          checks that hold for every draft
  python paper/check_paper.py --final  also refuses unfinished work

Every draft:
  - no en or em dash (U+2013, U+2014) in the sources or in the PDF's text;
  - no typographic "--" in main.tex or refs.bib (a "---" is not matched here;
    it renders as U+2014 and fails the PDF text check);
  - no bare number in the prose of main.tex outside the allow-list below.
    Result numbers come from numbers.tex (make_numbers.py); a number typed
    into the text would bypass that check;
  - no raster image and no unembedded font in the PDF, and no undefined
    reference ("??") in its text.
Final build only:
  - no "% FILL" marker in main.tex;
  - no \\pending value in numbers.tex;
  - the video link is set.
"""
import re
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
DASHES = ("\u2013", "\u2014")

# Numbers that are design or setup constants, not results: residency levels
# and layer counts, the model's weight size, the tenant's demand levels, the
# launch-time pressure levels and the card sizes in GB,
# calls per run and per phase, repetitions and clips, the benchmark's path
# step sizes, the deadline factor and the rescoring grid, the tenant's chunk
# size and safety margin, the contention duty cycle, the SciPy version, the
# levels counted from K=2 to 33, the upstream profiler's cap of 35 resident
# layers, and the significance level.
ALLOWED = {
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "10", "11", "12", "14", "16", "17",
    "18", "22", "24", "32", "33", "35", "36", "48", "70", "0.5", "1.00", "1.15", "1.30",
    "1.40", "1.50", "0.05", "0.005",
}
# Spans removed before numbers are looked for.
STRIP = [
    r"(?<!\\)%.*",                                          # comments
    r"\\(?:label|ref|cite|input|includegraphics|url|nolinkurl|href|begin|end)"
    r"(?:\[[^\]]*\])?\{[^}]*\}",                            # command arguments
    r"\\(?:setlength|tabcolsep)[^\n]*",
    r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}", r"\\multicolumn\{\d+\}",
    r"RTX~?\d{4}", r"driver~?\d+(?:\.\d+)+", r"PCIe~?\d\.\d(?:~x\d+)?",
    r"Alpamayo-R1-10B",
    r"\d+(?:\.\d+)?\\(?:columnwidth|textwidth|linewidth)",          # relative lengths
    r"\{\d+(?:\.\d+)?(?:pt|mm|in|cm)\}", r"\d+(?:\.\d+)?(?:pt|mm|in|cm)\b",
    r"\{@\{\}[lrc@{}]*\}",                                  # tabular column specs
    r"\$[^$]*\$",                                           # inline math (sizes, symbols)
]


def fail(msg, failures):
    failures.append(msg)
    print("FAIL", msg)


def main(final):
    failures = []
    main_tex = (PAPER / "main.tex").read_text()
    sources = [PAPER / "main.tex", PAPER / "refs.bib", PAPER / "numbers.tex",
               *sorted((PAPER / "figures").glob("*.tex")), *sorted(PAPER.glob("*.py")),
               *sorted((PAPER / "figures").glob("*.py"))]
    for f in sources:
        text = f.read_text()
        for d in DASHES:
            if d in text:
                fail(f"{f.name}: contains U+{ord(d):04X}", failures)
    for f in (PAPER / "main.tex", PAPER / "refs.bib"):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if re.search(r"(?<![<\-])--(?![>\-])", line.split("%")[0]):
                fail(f"{f.name}:{i}: typographic '--'", failures)
    pdf = PAPER / "main.pdf"
    if pdf.exists():
        text = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True,
                              text=True).stdout
        for d in DASHES:
            if d in text:
                fail(f"main.pdf: text contains U+{ord(d):04X}", failures)
        if "??" in text:
            fail("main.pdf: undefined reference or citation (??)", failures)
        images = subprocess.run(["pdfimages", "-list", str(pdf)], capture_output=True,
                                text=True).stdout.splitlines()[2:]
        if images:
            fail(f"main.pdf: {len(images)} raster image(s)", failures)
        fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True,
                               text=True).stdout.splitlines()[2:]
        for line in fonts:
            # columns: name type encoding emb sub uni object ID, with object ID
            # printed as two numbers; emb is fifth from the end
            if line.split()[-5] != "yes":
                fail(f"main.pdf: font not embedded: {line.split()[0]}", failures)
    else:
        fail("main.pdf missing", failures)

    body = main_tex.split(r"\begin{document}", 1)[1]
    for pattern in STRIP:
        body = re.sub(pattern, " ", body)
    for i, line in enumerate(body.splitlines(), 1):
        for num in re.findall(r"(?<![A-Za-z\\])\d+(?:\.\d+)?", line):
            if num not in ALLOWED:
                fail(f"bare number '{num}' in: {line.strip()[:90]}", failures)

    if final:
        if "% FILL" in main_tex:
            fail(f"{main_tex.count('% FILL')} FILL marker(s) left in main.tex", failures)
        if r"\pending" in (PAPER / "numbers.tex").read_text():
            fail("numbers.tex has pending values", failures)
        if "VIDEO-URL-NOT-SET" in main_tex:
            fail("video link not set", failures)

    print(f"\n{'ALL CHECKS PASS' if not failures else f'{len(failures)} FAILURE(S)'}"
          f" ({'final' if final else 'draft'} mode)")
    return not failures


if __name__ == "__main__":
    sys.exit(0 if main("--final" in sys.argv) else 1)
