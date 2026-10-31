"""Convert Conder's list of regular orientable maps into the compact table
shipped with ``hypertiling.pbc``.

Developer tool only; end users never run this. Usage::

    curl -o tools/raw/RegularOrientableMaps301.txt \\
        https://www.math.auckland.ac.nz/~conder/RegularOrientableMaps301.txt
    python tools/build_conder_table.py

The raw file lists every fully regular (rotary and reflexible) map on an
orientable surface of genus 2 to 301, up to isomorphism and duality
(M. Conder, 2012/2013).  Each entry looks like::

    R101.25 :  Type {8,8}_20  Order 1600  mV = 2  mF = 2  Self-dual
    Defining relations for automorphism group:
    [ T^2, (R * S)^2, ..., (R * S^-2)^4 ]

where the bracketed relator list may wrap over several lines.  The output is
a gzipped TSV with one row per map and the columns in ``COLUMNS``; relators
are stored as in the raw file with all whitespace removed.
"""

import gzip
import hashlib
import io
import re
import sys
from pathlib import Path

SOURCE_URL = "https://www.math.auckland.ac.nz/~conder/RegularOrientableMaps301.txt"
SOURCE_DATE = "2026-10-23"
SOURCE_SIZE = 3874162
SOURCE_SHA256 = "9d8f6a4e810a60bfc2927ab8827b0bd8249759f749cfa53d19abe2148ebec32a"

HERE = Path(__file__).resolve().parent
RAW_PATH = HERE / "raw" / "RegularOrientableMaps301.txt"
OUT_PATH = HERE.parent / "src" / "hypertiling" / "pbc" / "data" / "regular_orientable_maps_301.tsv.gz"

COLUMNS = ("label", "genus", "p", "q", "petrie", "order", "mV", "mF", "self_dual", "relators")
INT_COLUMNS = ("genus", "p", "q", "petrie", "order", "mV", "mF")

_HEADER = re.compile(
    r"^R(?P<genus>\d+)\.(?P<index>\d+) :\s+Type \{(?P<p>\d+),(?P<q>\d+)\}_(?P<petrie>\d+)"
    r"\s+Order (?P<order>\d+)\s+mV = (?P<mV>\d+)\s+mF = (?P<mF>\d+)\s*(?P<self_dual>Self-dual)?\s*$"
)
_GENUS = re.compile(r"^Genus (\d+)$")
_TOTAL = re.compile(r"^Total number of maps in list (?:below|above):\s+(\d+)\s*$")
_RELATIONS_INTRO = "Defining relations for automorphism group:"


def parse(text):
    """Parse the raw text into a list of records (dicts keyed by ``COLUMNS``).

    Also returns the totals stated in the file, so callers can compare them
    with the number of parsed entries.
    """
    lines = text.splitlines()
    records, totals = [], []
    section_genus = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if m := _TOTAL.match(line):
            totals.append(int(m.group(1)))
        elif m := _GENUS.match(line.strip()):
            section_genus = int(m.group(1))
        elif line.startswith("R") and (m := _HEADER.match(line)):
            rec = {k: int(m.group(k)) for k in INT_COLUMNS}
            rec["label"] = f"R{m.group('genus')}.{m.group('index')}"
            rec["self_dual"] = m.group("self_dual") is not None
            if section_genus is not None and rec["genus"] != section_genus:
                raise ValueError(f"{rec['label']} appears under 'Genus {section_genus}'")
            i += 1
            if lines[i].strip() != _RELATIONS_INTRO:
                raise ValueError(f"{rec['label']}: expected relations on line {i + 1}")
            i += 1
            chunk = lines[i]
            while "]" not in chunk:
                i += 1
                chunk += " " + lines[i]
            chunk = chunk.strip()
            if not (chunk.startswith("[") and chunk.endswith("]")) or chunk.count("[") != 1:
                raise ValueError(f"{rec['label']}: malformed relator list {chunk[:60]!r}")
            rec["relators"] = re.sub(r"\s+", "", chunk[1:-1])
            records.append({k: rec[k] for k in COLUMNS})
        elif line.startswith("R") and re.match(r"^R\d+\.\d+ :", line):
            raise ValueError(f"unparsed header on line {i + 1}: {line!r}")
        i += 1
    return records, totals


def _format_row(rec):
    return "\t".join(str(int(rec[k])) if k == "self_dual" else str(rec[k]) for k in COLUMNS)


def write_table(records, path):
    """Write records as a deterministic gzipped TSV (provenance comments first)."""
    buf = io.StringIO()
    buf.write(f"# Regular orientable maps of genus 2 to 301, M. Conder (2012, corrected 2013)\n")
    buf.write(f"# source: {SOURCE_URL}\n")
    buf.write(f"# downloaded: {SOURCE_DATE}  sha256: {SOURCE_SHA256}\n")
    buf.write("\t".join(COLUMNS) + "\n")
    for rec in records:
        buf.write(_format_row(rec) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
        gz.write(buf.getvalue().encode("ascii"))


def read_table(path):
    """Read a table written by ``write_table`` back into a list of records."""
    with gzip.open(path, "rt", encoding="ascii") as f:
        lines = [line.rstrip("\n") for line in f if not line.startswith("#")]
    header = tuple(lines[0].split("\t"))
    if header != COLUMNS:
        raise ValueError(f"unexpected columns {header}")
    records = []
    for line in lines[1:]:
        rec = dict(zip(COLUMNS, line.split("\t")))
        for k in INT_COLUMNS:
            rec[k] = int(rec[k])
        rec["self_dual"] = rec["self_dual"] == "1"
        records.append(rec)
    return records


def main(raw_path=RAW_PATH, out_path=OUT_PATH):
    data = Path(raw_path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if len(data) != SOURCE_SIZE or sha != SOURCE_SHA256:
        sys.exit(f"{raw_path}: size {len(data)}, sha256 {sha} do not match the recorded download")
    records, totals = parse(data.decode("ascii"))
    if any(t != len(records) for t in totals) or not totals:
        sys.exit(f"parsed {len(records)} entries, file states {totals}")
    write_table(records, Path(out_path))
    if read_table(Path(out_path)) != records:
        sys.exit("round trip through the table changed the records")
    print(f"wrote {len(records)} maps to {out_path} ({Path(out_path).stat().st_size} bytes)")


if __name__ == "__main__":
    main(*sys.argv[1:])
