"""Tests for hypertiling.pbc (Conder-based periodic boundary conditions)."""
import importlib.util
import math
import os
import random
import re
import subprocess
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

import hypertiling.pbc
from hypertiling.pbc import conder, pbc_menu, todd_coxeter, words

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"
TABLE = REPO / "src" / "hypertiling" / "pbc" / "data" / "regular_orientable_maps_301.tsv.gz"


def _load_build_tool():
    spec = importlib.util.spec_from_file_location("build_conder_table", TOOLS / "build_conder_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load_build_tool()

needs_raw = pytest.mark.skipif(not build.RAW_PATH.exists(), reason="raw Conder file not downloaded (tools/raw/)")


def test_import():
    assert hypertiling.pbc.__name__ == "hypertiling.pbc"


# --- Step 1: raw data -> compact table ---------------------------------------


@pytest.fixture(scope="module")
def table():
    return build.read_table(TABLE)


@pytest.fixture(scope="module")
def raw_parsed():
    records, totals = build.parse(build.RAW_PATH.read_text(encoding="ascii"))
    return records, totals


def test_table_size_on_disk():
    assert 250_000 < TABLE.stat().st_size < 350_000


def test_table_count_and_unique_labels(table):
    assert len(table) == 15824
    assert len({r["label"] for r in table}) == 15824


def test_table_genus_101_count(table):
    assert sum(r["genus"] <= 101 for r in table) == 3378


@pytest.mark.parametrize("check", ["p<=q", "order", "euler", "multiplicity", "self_dual", "label_genus"])
def test_table_row_invariants(table, check):
    bad = []
    for r in table:
        p, q, n, g = r["p"], r["q"], r["order"], r["genus"]
        ok = {
            "p<=q": p <= q,
            "order": n % 4 == 0 and n % (2 * p) == 0 and n % (2 * q) == 0,
            "euler": n // (2 * q) - n // 4 + n // (2 * p) == 2 - 2 * g,
            "multiplicity": p % r["mF"] == 0 and q % r["mV"] == 0,
            "self_dual": not r["self_dual"] or (p == q and r["mV"] == r["mF"]),
            "label_genus": r["label"].startswith(f"R{g}."),
        }[check]
        if not ok:
            bad.append(r["label"])
    assert bad == []


def test_table_every_genus_has_one_face_map(table):
    by_genus = Counter(r["genus"] for r in table)
    assert set(by_genus) == set(range(2, 302))
    for g in range(2, 302):
        assert any(r["genus"] == g and r["p"] == r["q"] == 4 * g and r["order"] == 8 * g for r in table), g


@pytest.mark.parametrize(
    "label, p, q, petrie, order, mV, mF, self_dual",
    [
        ("R2.6", 8, 8, 2, 16, 8, 8, True),
        ("R99.13", 8, 8, 14, 1568, 1, 1, False),
        ("R101.25", 8, 8, 20, 1600, 2, 2, True),
    ],
)
def test_table_spot_checks(table, label, p, q, petrie, order, mV, mF, self_dual):
    (r,) = [r for r in table if r["label"] == label]
    assert (r["p"], r["q"], r["petrie"], r["order"], r["mV"], r["mF"], r["self_dual"]) == (
        p, q, petrie, order, mV, mF, self_dual)


@needs_raw
def test_raw_parse_matches_stated_total(raw_parsed):
    records, totals = raw_parsed
    assert totals == [15824, 15824]
    assert len(records) == 15824


@needs_raw
def test_raw_roundtrip(raw_parsed, table):
    records, _ = raw_parsed
    assert table == records


@needs_raw
def test_raw_spot_check_text():
    text = build.RAW_PATH.read_text(encoding="ascii")
    assert "R2.6 :  Type {8,8}_2  Order 16  mV = 8  mF = 8  Self-dual" in text
    assert "R99.13 :  Type {8,8}_14  Order 1568  mV = 1  mF = 1" in text
    assert "R101.25 :  Type {8,8}_20  Order 1600  mV = 2  mF = 2  Self-dual" in text


@needs_raw
def test_raw_genus_101_file_agrees(raw_parsed):
    path = build.RAW_PATH.with_name("RegularOrientableMaps101.txt")
    if not path.exists():
        pytest.skip("genus-101 file not downloaded")
    small, totals = build.parse(path.read_text(encoding="ascii"))
    assert totals == [3378, 3378] and len(small) == 3378
    big = [r for r in raw_parsed[0] if r["genus"] <= 101]
    assert small == big  # same labels, invariants and relators


# --- Step 2: loader and menu (conder.py) -------------------------------------


def _item_order(item):
    genus, index = item.label.rstrip("*").lstrip("R").split(".")
    return (item.sites, item.multiplicity, int(genus), int(index), item.label.endswith("*"))


def test_menu_88_counts():
    menu = pbc_menu(8, 8)
    assert len(menu) == 551
    assert sum(not m.label.endswith("*") for m in menu) == 374
    assert sum(m.label.endswith("*") for m in menu) == 177
    assert sum(m.multiplicity == 1 for m in menu) == 360
    assert len(pbc_menu(8, 8, simple=True)) == 360
    assert len(pbc_menu(8, 8, simple=False)) == 191


def test_menu_88_sizes_near_100():
    menu = pbc_menu(8, 8)
    assert sorted({m.sites for m in menu if 60 <= m.sites <= 130}) == [64, 72, 81, 84, 90, 98, 100, 128]
    assert [m.label for m in pbc_menu(8, 8, simple=True) if m.sites == 98] == ["R99.13", "R99.13*"]
    assert [(m.label, m.multiplicity) for m in menu if m.sites == 100] == [("R101.25", 2), ("R101.26", 2)]


@pytest.mark.parametrize("p, q, n", [(3, 7, 10), (7, 3, 10), (3, 8, 34), (8, 3, 34)])
def test_menu_counts_small_types(p, q, n):
    assert len(pbc_menu(p, q)) == n


def test_menu_dual_types_have_equal_length():
    index = conder._index()
    assert all(len(index.get((q, p), ())) == len(maps) for (p, q), maps in index.items())


def test_menu_duals_of_small_maps():
    (item,) = [m for m in pbc_menu(8, 3) if m.label == "R2.1*"]
    assert item == ("R2.1*", 2, 6, 2, False)
    (klein,) = [m for m in pbc_menu(7, 3) if m.label == "R3.1*"]
    assert (klein.genus, klein.sites, klein.multiplicity) == (3, 24, 1)
    (klein,) = [m for m in pbc_menu(3, 7) if m.label == "R3.1"]
    assert (klein.genus, klein.sites, klein.multiplicity) == (3, 56, 1)


def test_menu_dual_record_swaps_fields():
    (entry,) = [m for m in conder.conder_maps(3, 8) if m.label == "R2.1"]
    (dual,) = [m for m in conder.conder_maps(8, 3) if m.label == "R2.1*"]
    assert (entry.p, entry.q, entry.mV, entry.mF, entry.dual) == (3, 8, 2, 1, False)
    assert (dual.p, dual.q, dual.mV, dual.mF, dual.dual) == (8, 3, 1, 2, True)
    assert (dual.genus, dual.order, dual.petrie, dual.relators) == (entry.genus, entry.order, entry.petrie, entry.relators)
    assert (entry.sites, dual.sites) == (16, 6)


def test_menu_sort_order():
    for p, q in conder._index():
        menu = pbc_menu(p, q)
        keys = [_item_order(m) for m in menu]
        assert keys == sorted(keys), (p, q)


def test_menu_items_match_table(table):
    """Every listed map appears once under {p,q}, and its dual (unless self-dual) once under {q,p}."""
    expected = Counter()
    for r in table:
        n, p, q = r["order"], r["p"], r["q"]
        expected[(p, q, r["label"], r["genus"], n // (2 * p), r["mF"], r["self_dual"])] += 1
        if not r["self_dual"]:
            expected[(q, p, r["label"] + "*", r["genus"], n // (2 * q), r["mV"], False)] += 1
    got = Counter((p, q) + tuple(m) for p, q in conder._index() for m in pbc_menu(p, q))
    assert got == expected
    assert sum(got.values()) == 15824 + sum(not r["self_dual"] for r in table) == 29246


def test_loader_matches_build_tool(table):
    assert conder.COLUMNS == build.COLUMNS
    assert [{k: getattr(m, k) for k in build.COLUMNS} for m in conder._read_table()] == table


def test_menu_one_site_items_are_all_loops():
    # one per genus 2..301 each: the self-dual one-face {4g,4g} map, and the dual of the one-vertex {2g+1,4g+2} map
    one_site = [(p, m) for p, q in conder._index() for m in pbc_menu(p, q) if m.sites == 1]
    assert len(one_site) == 600
    assert all(m.multiplicity == p for p, m in one_site)  # each of the p/2 edges borders the site on both sides


def test_menu_filters():
    full = list(pbc_menu(8, 8))
    assert list(pbc_menu(8, 8, simple=True)) == [m for m in full if m.multiplicity == 1]
    assert list(pbc_menu(8, 8, simple=False)) == [m for m in full if m.multiplicity > 1]
    assert list(pbc_menu(8, 8, max_sites=100)) == [m for m in full if m.sites <= 100]
    assert [m.label for m in pbc_menu(8, 8, simple=True, max_sites=98)][-2:] == ["R99.13", "R99.13*"]
    assert list(pbc_menu(8, 8, max_sites=0)) == []


def test_menu_filters_are_keyword_only():
    with pytest.raises(TypeError):
        pbc_menu(8, 8, 100)  # would otherwise silently mean simple=True


@pytest.mark.parametrize("p, q", [(8, 8), (3, 1000)])  # also for a type without maps
@pytest.mark.parametrize("kwargs, match", [
    ({"simple": "no"}, "simple"),
    ({"simple": 2}, "simple"),
    ({"simple": 1}, "simple"),  # equal to True, but not a bool
    ({"simple": 0.0}, "simple"),
    ({"max_sites": True}, "max_sites"),
    ({"max_sites": "100"}, "max_sites"),
    ({"max_sites": 99.5}, "max_sites"),
])
def test_menu_rejects_bad_filters(p, q, kwargs, match):
    with pytest.raises(ValueError, match=match):
        pbc_menu(p, q, **kwargs)


@pytest.mark.parametrize("p, q", [(4, 4), (3, 6), (6, 3), (3, 3), (4, 3), (2, 8), (8, 2)])
def test_menu_rejects_non_hyperbolic_types(p, q):
    with pytest.raises(ValueError, match="hypertiling"):
        pbc_menu(p, q)


def test_menu_rejects_non_integers():
    with pytest.raises(ValueError, match="integers"):
        pbc_menu(8.0, 8)


def test_menu_accepts_numpy_integers():
    menu = pbc_menu(np.int64(8), np.int32(8), max_sites=np.int64(98))
    assert list(menu) == list(pbc_menu(8, 8, max_sites=98))
    assert {type(menu.p), type(menu.q), type(menu.max_sites)} == {int}
    assert pbc_menu(8, 8, simple=np.True_).simple is True


def test_menu_empty_for_unlisted_hyperbolic_type():
    assert list(pbc_menu(3, 1000)) == []
    assert repr(pbc_menu(3, 1000)) == "{3,1000}: 0 periodic lattices from Conder's regular maps of genus 2 to 301"


def test_menu_prints_as_table():
    lines = repr(pbc_menu(8, 8, simple=True, max_sites=98)).splitlines()
    assert lines[1].split() == ["label", "genus", "sites", "multiplicity", "self-dual"]
    assert lines[-2].split() == ["R99.13", "99", "98", "1", "no"]
    assert lines[-1].split() == ["R99.13*", "99", "98", "1", "no"]
    assert len({len(line.rsplit(" ", 1)[0]) for line in lines[1:]}) == 1  # last column starts at one offset
    assert repr(pbc_menu(8, 8, max_sites=1)).splitlines()[-1].split() == ["R2.6", "2", "1", "8", "yes"]
    assert str(pbc_menu(8, 8)) == repr(pbc_menu(8, 8))


@pytest.mark.parametrize("p, q, kwargs, title", [
    (8, 8, {}, "{8,8}: 551 periodic lattices"),
    (8, 3, {"max_sites": 6}, "{8,3}: 1 of 34 periodic lattices (at most 6 sites)"),
    (8, 8, {"simple": True, "max_sites": 98}, "{8,8}: 51 of 551 periodic lattices (simple only, at most 98 sites)"),
    (8, 8, {"simple": False}, "{8,8}: 191 of 551 periodic lattices (multiple edges only)"),
    (8, 8, {"max_sites": 0}, "{8,8}: 0 of 551 periodic lattices (at most 0 sites)"),
    (8, 8, {"max_sites": 1}, "{8,8}: 1 of 551 periodic lattices (at most 1 site)"),
])
def test_menu_title_names_the_filters(p, q, kwargs, title):
    menu = pbc_menu(p, q, **kwargs)
    assert repr(menu).splitlines()[0] == title + " from Conder's regular maps of genus 2 to 301"
    assert (menu.total, menu.simple, menu.max_sites) == (len(pbc_menu(p, q)), kwargs.get("simple"), kwargs.get("max_sites"))


def test_menu_loads_table_lazily():
    """Importing hypertiling.pbc must not open the data file; the first menu call opens it once."""
    code = textwrap.dedent(
        f"""
        import sys
        opened = []

        def hook(event, args):
            if event == "open" and {conder.DATA_FILE!r} in str(args[0]):
                opened.append(args[0])

        sys.addaudithook(hook)
        import hypertiling.pbc
        print(hypertiling.pbc.__file__)
        print(len(opened))
        hypertiling.pbc.pbc_menu(8, 8)
        print(len(opened))
        hypertiling.pbc.pbc_menu(7, 3)
        print(len(opened))
        """
    )
    # run the child on the copy under test, not on whatever hypertiling the environment has installed
    src = Path(hypertiling.pbc.__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(src), os.environ.get("PYTHONPATH")]))}
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    child_file, *counts = out.stdout.splitlines()
    assert Path(child_file).resolve() == Path(hypertiling.pbc.__file__).resolve()
    assert counts == ["0", "1", "1"]


# --- Step 3: relator parser (words.py) ---------------------------------------

R, S, T = 1, 2, 3

# The syntax of the relators column, written independently of words.py: products of
# generator powers, parenthesised products or two-argument commutators with an optional
# power, no nesting, and no whitespace.
_GEN_POWER = r"[RST](?:\^-?[0-9]+)?"
_PRODUCT = rf"{_GEN_POWER}(?:\*{_GEN_POWER})*"
_FACTOR = rf"(?:{_GEN_POWER}|\({_PRODUCT}(?:,{_PRODUCT})?\)(?:\^-?[0-9]+)?)"
_RELATOR = rf"{_FACTOR}(?:\*{_FACTOR})*"


@pytest.fixture(scope="module")
def relators(table):
    """Parsed relators of every listed map, by label."""
    return {r["label"]: words.parse_relators(r["relators"]) for r in table}


@pytest.mark.parametrize("text, word", [
    ("R", [R]),
    ("T^2", [T, T]),
    ("S^-7", [-S] * 7),
    ("R^12", [R] * 12),
    ("(R, S)", [-R, -S, R, S]),  # Magma's commutator (A, B) = A^-1 * B^-1 * A * B
    ("(R * S^-2)^4", [R, -S, -S] * 4),
    ("R * S^2", [R, S, S]),  # ^ binds more tightly than *
    ("(R * S)^-2", [-S, -R, -S, -R]),
    ("(R * T, S)", [-T, -R, -S, R, T, S]),
    ("(R, S * T)", [-R, -T, -S, R, S, T]),  # the second argument is inverted and reversed too
    ("(R, S)^-1", [-S, -R, S, R]),
    ("((R, S) * T)^2", [-R, -S, R, S, T] * 2),
    ("(R)", [R]),
    ("R * R^-1", []),
    ("S^3 * S^-1", [S, S]),
    ("R * R^-2", [-R]),  # the left factor cancels completely
    ("R * S * (S^-1 * R^-1 * T)", [T]),  # several letters cancel where two factors meet
    ("R * (S * T)^2 * T^-1 * S^-1 * T^-1 * S^-1", [R]),
    ("(R * S * R^-1)^3", [R, S, S, S, -R]),
    ("(R * S * R^-1)^-3", [R, -S, -S, -S, -R]),  # a negative power of a word that is not cyclically reduced
    ("(R, R)", []),
    ("R^0", []),
    ("", []),
    (" ", []),
    (" T ^ 2 ", [T, T]),
    ("R^ - 2\n*\tS", [-R, -R, S]),
])
def test_parse_word(text, word):
    assert words.parse_word(text) == word


@pytest.mark.parametrize("text", [
    "R *", "* R", "R ** S", "R S", "RS", "-R", "R, S",
    "R^", "R^-", "R^S", "R^2^3", "R^(2)", "R^1 2", "R^1.5", "R^+2", "R^--2",
    "R^٣", "R^²",  # non-ASCII digits
    "(R", "(R, S", "R)", "()", "(R,)", "(, R)", "[R]",
    "(R, S, T)",  # Magma's left-normed commutators of three or more arguments are not supported
    "X", "r", "R_1",
])
def test_parse_word_rejects(text):
    with pytest.raises(ValueError, match=r"^\[hypertiling\] Error: cannot parse"):
        words.parse_word(text)


def test_parse_errors_give_the_position():
    with pytest.raises(ValueError, match=r"at position 6: expected an integer exponent, found 'x'$"):
        words.parse_word("R * S^x")
    with pytest.raises(ValueError, match=r"at position 3: expected R, S, T or '\(', found the end$"):
        words.parse_word("R *")
    with pytest.raises(ValueError, match=r"at position 4: expected R, S, T or '\(', found 'x'$"):
        words.parse_word("R * x")  # the position of the token, not of the whitespace before it
    with pytest.raises(ValueError, match=r"at position 5: expected '\*' or '\)', found the end$"):
        words.parse_word("(R, S")
    with pytest.raises(ValueError, match=r"at position 4: expected R, S, T or '\(', found ','$"):
        words.parse_relators("T^2,,R")


def test_parse_limits():
    """Nesting and exponents are limited far above Conder's lists, with the usual ValueError beyond."""
    assert words.parse_word("(" * 100 + "R" + ")" * 100) == [R]
    assert words.parse_word(" * ".join(["(R)"] * 101)) == [R] * 101  # the limit is on depth, not on the number
    assert words.parse_word("(R, R)^999999") == []
    with pytest.raises(ValueError, match=r"at position 100: expected R, S or T \(parentheses nest at most 100 deep\), "
                                         r"found '\('$"):
        words.parse_word("(" * 101 + "R" + ")" * 101)
    for text in ["(" * 1000, "(R," * 1000 + "R" + ")" * 1000]:  # not a RecursionError
        with pytest.raises(ValueError, match="nest at most 100 deep"):
            words.parse_relators("T^2," + text)
    with pytest.raises(ValueError, match=r"at position 2: expected an exponent of at most 6 digits, found '1000000'$"):
        words.parse_word("R^1000000")
    # neither an OverflowError nor the ValueError of Python's limit on the digits of an int
    for text in ["R^99999999999999999999", "(R, R)^" + "9" * 20, "R^" + "0" * 5000 + "1"]:
        with pytest.raises(ValueError, match="at most 6 digits"):
            words.parse_word(text)


def test_parse_relators_splits_at_top_level_commas():
    assert words.parse_relators("T^2,(R,S),R^-5") == [[T, T], [-R, -S, R, S], [-R] * 5]
    assert words.parse_relators("") == words.parse_relators(" ") == []


def test_parse_relators_reads_conder_text():
    raw = "T^2, S * R^2 * S, (R, S), (R * T)^2, (S * T)^2, R^-5"  # R2.4, as printed in Conder's file
    (entry,) = [m for m in conder.conder_maps(5, 10) if m.label == "R2.4"]
    assert entry.relators == raw.replace(" ", "")
    assert words.parse_relators(raw) == words.parse_relators(entry.relators) == [
        [T, T], [S, R, R, S], [-R, -S, R, S], [R, T, R, T], [S, T, S, T], [-R] * 5]


@pytest.mark.parametrize("text", ["T^2,,R", "T^2,", ",T^2", ",", "T^2;R", "[T^2,R]"])
def test_parse_relators_rejects(text):
    with pytest.raises(ValueError, match=r"^\[hypertiling\] Error: cannot parse"):
        words.parse_relators(text)


def test_free_reduce_and_inverse():
    assert words.free_reduce([R, S, -S, -R, T, T, -T]) == [T]
    assert words.free_reduce([R, -S]) == [R, -S]
    assert words.inverse([R, -S, T]) == [-T, S, -R]
    assert words.inverse([]) == []


@pytest.mark.parametrize("word, text", [
    ([], ""),
    ([R], "R"),
    ([-R], "R^-1"),
    ([S] * 12, "S^12"),
    ([R, -S, -S, T], "R * S^-2 * T"),
    ([R, -R], "R * R^-1"),  # written as given, not reduced
])
def test_format_word(word, text):
    assert words.format_word(word) == text


def test_format_word_accepts_numpy_integers():
    assert words.format_word(np.array([R, -S, -S])) == "R * S^-2"


@pytest.mark.parametrize("word", [[0], [4], [R, -4], [1.0], [R, 1.0], np.array([1.0, -2.0]), ["R"], [None], [True],
                                  [S, False]])
def test_format_word_rejects_non_letters(word):
    with pytest.raises(ValueError, match="not a letter"):
        words.format_word(word)


def test_relators_use_only_the_parsed_syntax(table):
    """Only R, S and T occur, parentheses are never nested, and every commutator has two arguments."""
    relator_list = re.compile(rf"{_RELATOR}(?:,{_RELATOR})*")
    commutators = Counter()
    for r in table:
        assert relator_list.fullmatch(r["relators"]), r["label"]
        commutators.update(re.findall(r"\(([^()]*,[^()]*)\)", r["relators"]))
    assert sum(commutators.values()) == 899
    assert commutators == {"R,S": 899}  # in fact (R, S) is the only one


def test_relators_all_parse(relators):
    assert len(relators) == 15824
    rels = [w for ws in relators.values() for w in ws]
    assert len(rels) == 120908  # 62,965 products, 57,044 powers (w)^n and 899 commutators
    assert all(rels)  # no relator reduces to the empty word
    assert {x for w in rels for x in w} == {R, S, T, -R, -S}  # T^-1 never occurs
    assert all(a != -b for w in rels for a, b in zip(w, w[1:]))  # freely reduced


def test_relators_split_at_top_level_commas(table, relators):
    """parse_relators returns each map's relators in the given order, as split by the independent regex."""
    texts = {r["label"]: re.findall(_RELATOR, r["relators"]) for r in table}
    parsed = {text: words.parse_word(text) for text in dict.fromkeys(t for ts in texts.values() for t in ts)}  # 8,837
    for label, ts in texts.items():
        assert [parsed[text] for text in ts] == relators[label], label


def test_format_word_round_trip(relators):
    for w in dict.fromkeys(tuple(w) for ws in relators.values() for w in ws):  # 8,837 distinct words
        assert words.parse_word(words.format_word(w)) == list(w)


def test_format_word_writes_conder_syntax(table):
    """Every product of generator powers in the table is written back exactly as Conder writes it."""
    raw = "R * S^-1 * T * S * R^-5 * T * R"  # R4.10, as printed in Conder's file
    assert words.format_word(words.parse_word(raw)) == raw
    products = [text for r in table for text in re.findall(_PRODUCT, r["relators"])]
    assert len(products) == 121807  # the products above, the insides of the powers, and R and S twice per commutator
    for text in dict.fromkeys(products):  # 8,792 distinct
        assert words.format_word(words.parse_word(text)).replace(" ", "") == text


# --- Step 4: Todd-Coxeter (todd_coxeter.py) ----------------------------------

FACES, VERTICES, ROTATIONS = [[R], [T]], [[S], [T]], [[R], [S]]


def _map(label):
    """The menu record of a listed map, or of the dual of one for a label ending in '*'."""
    (m,) = [m for maps in conder._index().values() for m in maps if m.label == label]
    return m


def _inverses(table):
    inverses = []
    for perm in table.perms:
        inverse = [0] * len(perm)
        for c, d in enumerate(perm):
            inverse[d] = c
        inverses.append(inverse)
    return inverses


def _act(table, inverses, coset, word):
    for x in word:
        coset = table.perms[x - 1][coset] if x > 0 else inverses[-x - 1][coset]
    return coset


def _check_table(table, relators, subgroup=()):
    """The table is valid and standardised, and its statistics are consistent."""
    n = table.index
    assert len(table.perms) == 3
    assert all(sorted(perm) == list(range(n)) for perm in table.perms)  # every column is a permutation
    inverses = _inverses(table)
    for w in relators:  # every relator traces a closed loop from every coset
        assert all(_act(table, inverses, c, w) == c for c in range(n)), words.format_word(w)
    for w in subgroup:  # every subgroup generator fixes coset 0
        assert _act(table, inverses, 0, w) == 0, words.format_word(w)
    # standardised: reading the rows in order, each in the columns R, R^-1, S, S^-1, T, T^-1,
    # the cosets first appear in the order 1, 2, ..., n - 1
    columns = [table.perms[0], inverses[0], table.perms[1], inverses[1], table.perms[2], inverses[2]]
    seen = 1
    for c in range(n):
        for column in columns:
            if column[c] >= seen:
                assert column[c] == seen
                seen += 1
    assert seen == n
    assert n <= table.max_live <= table.defined


@pytest.mark.parametrize("p, q, order", [(3, 3, 24), (3, 4, 48), (4, 3, 48), (3, 5, 120), (5, 3, 120),
                                         (2, 2, 8), (2, 7, 28)])
def test_spherical_triangle_group_orders(p, q, order):
    relators = todd_coxeter.triangle_relators(p, q)
    table = todd_coxeter.enumerate_cosets(relators)  # cosets of the trivial subgroup
    assert table.index == order
    _check_table(table, relators)


@pytest.mark.parametrize("p, q, faces, vertices", [(3, 3, 4, 4), (4, 3, 6, 8), (3, 4, 8, 6), (5, 3, 12, 20),
                                                   (3, 5, 20, 12)])
def test_platonic_solids(p, q, faces, vertices):
    relators = todd_coxeter.triangle_relators(p, q)
    for subgroup, index in [(FACES, faces), (VERTICES, vertices), (ROTATIONS, 2)]:
        table = todd_coxeter.enumerate_cosets(relators, subgroup)
        assert table.index == index
        _check_table(table, relators, subgroup)


@pytest.mark.parametrize("text, subgroup, index", [
    ("R^2, S^3, (R * S)^2, T", [], 6),  # S3
    ("R^2, S^3, (R * S)^3, T", [], 12),  # A4
    ("R^2, S^3, (R * S)^4, T", [], 24),  # S4
    ("R^2, S^3, (R * S)^5, T", [], 60),  # A5
    ("R^2, S^3, (R * S)^5, T", [[R]], 30),  # A5 over subgroups of order 2, 3 and 5
    ("R^2, S^3, (R * S)^5, T", [[S]], 20),
    ("R^2, S^3, (R * S)^5, T", [[R, S]], 12),
    ("R^2, S^3, (R * S)^7, (R, S)^4, T", [], 168),  # PSL(2,7)
    ("R^4, R^2 * S^-2, S^-1 * R * S * R, T", [], 8),  # quaternion group
    ("S^-1 * R * S * R^-2, R^-1 * S * R * S^-2, T", [], 1),  # trivial, which only coincidences show
    ("R^2, S^2, T^2, (R * S)^3, (S * T)^3, (R * T)^2", [], 24),  # Coxeter groups A3, B3, H3
    ("R^2, S^2, T^2, (R * S)^4, (S * T)^3, (R * T)^2", [], 48),
    ("R^2, S^2, T^2, (R * S)^5, (S * T)^3, (R * T)^2", [], 120),
    ("R^7, S, T", [], 7),
    ("R^7, S, T", [[R, R, R]], 1),  # R^3 generates the cyclic group of order 7
    ("", [[R], [S], [T]], 1),  # the free group is infinite, but this subgroup is all of it
    ("", [[R], [S], [T], [], [R, -R]], 1),  # empty and trivial generators are fine
    ("T^2, R^3, S^5, (R * S)^2, (R * T)^2, (S * T)^2", [[R], [T], [T, R], [R, T, R, T]], 20),  # redundant generators
])
def test_known_groups(text, subgroup, index):
    relators = words.parse_relators(text)
    table = todd_coxeter.enumerate_cosets(relators, subgroup)
    assert table.index == index
    _check_table(table, relators, subgroup)


@pytest.mark.parametrize("L", range(1, 7))
def test_square_torus(L):
    """{4,4} with the translation R * S^-1 of order L: the L x L torus, Order 8 L^2, with L^2 faces."""
    relators = todd_coxeter.triangle_relators(4, 4) + [words.parse_word(f"(R * S^-1)^{L}")]
    assert todd_coxeter.enumerate_cosets(relators).index == 8 * L * L
    faces = todd_coxeter.enumerate_cosets(relators, FACES)
    assert faces.index == L * L
    _check_table(faces, relators, FACES)


@pytest.mark.parametrize("subgroup", [[], FACES])
def test_infinite_triangle_group_stops_at_max_cosets(subgroup):
    """Delta(2,8,8) without extra relators is infinite: a clear error instead of a hang."""
    with pytest.raises(RuntimeError, match=r"^\[hypertiling\] Error: coset enumeration could not finish within "
                                           r"max_cosets=10000 cosets: the table is full, and a lookahead found no "
                                           r"coset to free and no entry to deduce\.  The subgroup may have infinite "
                                           r"index"):
        todd_coxeter.enumerate_cosets(todd_coxeter.triangle_relators(8, 8), subgroup, max_cosets=10_000)


@pytest.mark.parametrize("text", [
    "",  # free group
    "R^4, S^4, T^2, (R * S)^2, (R * T)^2, (S * T)^2",  # Euclidean {4,4}
    "R^3, S^7, T^2, (R * S)^2, (R * T)^2, (S * T)^2",  # hyperbolic {3,7}
    "(R, S), (R, T), (S, T)",  # Z^3
    "S^-1 * R * S * R^-2, T",  # Baumslag-Solitar BS(1,2)
    "R",  # S and T stay free
])
def test_infinite_groups_raise(text):
    with pytest.raises(RuntimeError, match=r"could not finish within max_cosets=2000 cosets"):
        todd_coxeter.enumerate_cosets(words.parse_relators(text), max_cosets=2000)


def test_lookahead_cap(monkeypatch):
    """Exactly 16 lookaheads are allowed.  The 49 faces of R49.56 need 16 in a table of 52 and finish, and 17 in
    a table of 51 and stop; with room to spare, they finish.  (These sizes depend on the order of the relators in
    map_relators; recompute them when it changes.)"""
    relators = todd_coxeter.map_relators(_map("R49.56"))
    full = todd_coxeter.enumerate_cosets(relators, FACES)
    assert full.index == 49
    enumeration = todd_coxeter._Enumeration(relators, FACES, 52)
    enumeration.run()
    assert enumeration.lookaheads == todd_coxeter.MAX_LOOKAHEADS == 16
    assert enumeration.standardised() == full.perms
    with pytest.raises(RuntimeError, match=r"max_cosets=51 cosets: the table is full, and 16 lookaheads have not "
                                           r"made enough room\.  .* otherwise raise max_cosets\.$"):
        todd_coxeter.enumerate_cosets(relators, FACES, max_cosets=51)
    monkeypatch.setattr(todd_coxeter, "MAX_LOOKAHEADS", 17)
    assert todd_coxeter.enumerate_cosets(relators, FACES, max_cosets=51).perms == full.perms


def test_lookahead_in_a_tiny_table():
    """The trivial group, which needs 21 cosets without lookahead.  In a table of 6 a lookahead frees no coset
    but deduces entries, and the enumeration finishes from there; in a table of 5 a lookahead finds nothing."""
    relators = words.parse_relators("S^-1 * R * S * R^-2, R^-1 * S * R * S^-2, T")
    assert todd_coxeter.enumerate_cosets(relators, max_cosets=6) == (((0,), (0,), (0,)), 6, 6)
    with pytest.raises(RuntimeError, match="a lookahead found no coset to free and no entry to deduce"):
        todd_coxeter.enumerate_cosets(relators, max_cosets=5)


@pytest.mark.parametrize("relators, subgroup, max_cosets", [
    (words.parse_relators("R^2, S^3, (R * S)^7, (R, S)^4, T"), [], 169),  # PSL(2,7): 168 cosets, 335 without lookahead
    (todd_coxeter.map_relators(_map("R3.1")), FACES, 57),
    (todd_coxeter.map_relators(_map("R39.7")), FACES, 29),
    (todd_coxeter.map_relators(_map("R99.13")), FACES, 99),
    (todd_coxeter.map_relators(_map("R301.18")), FACES, 605),
    (words.parse_relators("S^-1 * R * S * R^-2, R^-1 * S * R * S^-2, T"), [], 10),
    # The table fills while the subgroup generators are traced from coset 0.  The twelve-letter block is
    # (R * S)^2 * (R * T)^2 * (S * T)^2 = 1, so the long generator is R, and the cosets are the 20 faces.
    (todd_coxeter.triangle_relators(3, 5), [[T], [R] + [R, S, R, S, R, T, R, T, S, T, S, T] * 3], 25),
    (todd_coxeter.triangle_relators(3, 4), [[S], [-T, S, S, R, -T, -T, S, T, R, R, T, -S, T, -R, -T, -T, -S, T, S,
                                                  -T, -S]], 12),  # index 2
])
def test_lookahead_gives_the_same_table(relators, subgroup, max_cosets):
    full = todd_coxeter.enumerate_cosets(relators, subgroup)
    # The enumeration is deterministic until the table is full.  Without a limit it needs more than
    # max_cosets live cosets at once, so the squeezed run fills its table and can only finish after a lookahead.
    assert full.max_live > max_cosets
    squeezed = todd_coxeter.enumerate_cosets(relators, subgroup, max_cosets=max_cosets)
    assert squeezed.defined >= max_cosets  # not >: a lookahead may finish the enumeration without new cosets
    assert squeezed.max_live <= max_cosets
    assert squeezed.perms == full.perms
    _check_table(squeezed, relators, subgroup)


@pytest.mark.parametrize("relators, subgroup, max_cosets, statistics", [
    # many coincidences: far fewer cosets alive at once than defined
    (words.parse_relators("R^2, S^3, (R * S)^7, (R, S)^4, T"), [], todd_coxeter.DEFAULT_MAX_COSETS, (168, 542, 335)),
    # each row is completed in all six columns, the inverse ones included
    ([[-T, -T, -R, T], [S, -T, -R, -T, R, -S], [S, S, -R, T, T, T, -R, -S]], [[R, S]], 1000, (2, 72, 70)),
    # a lookahead skips the dead cosets, and scans the coset being processed
    ([[-R, -S, -T, R], [-S, R, -S]], [[R]], 3, (2, 4, 3)),
    ([[T, -S], [-S, T, S]], [[R, S]], 2, (1, 2, 2)),
])
def test_statistics(relators, subgroup, max_cosets, statistics):
    """The index, the cosets defined and the most alive at once, pinned for a few small cases.

    These numbers depend on the details of the strategy; recompute them when it is changed on purpose.
    """
    table = todd_coxeter.enumerate_cosets(relators, subgroup, max_cosets=max_cosets)
    assert (table.index, table.defined, table.max_live) == statistics
    _check_table(table, relators, subgroup)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("relators, subgroup", [
    (todd_coxeter.map_relators(_map("R3.1")), []),
    (todd_coxeter.map_relators(_map("R3.1*")), VERTICES),
    (todd_coxeter.map_relators(_map("R99.13")), FACES),
    (words.parse_relators("R^2, S^3, (R * S)^7, (R, S)^4, T"), []),
    (todd_coxeter.triangle_relators(3, 5), []),
    (todd_coxeter.triangle_relators(4, 4) + [words.parse_word("(R * S^-1)^4")], FACES),
])
def test_shuffled_relators_give_the_same_table(seed, relators, subgroup):
    reference = todd_coxeter.enumerate_cosets(relators, subgroup)
    shuffled = random.Random(seed).sample(relators, len(relators))
    table = todd_coxeter.enumerate_cosets(shuffled, subgroup)
    assert table.index == reference.index
    assert table.perms == reference.perms  # even the numbering does not depend on the order


def test_redundant_relators_give_the_same_table():
    """The standardised table depends only on the group and subgroup, not on the presentation."""
    relators = todd_coxeter.triangle_relators(3, 5)
    reference = todd_coxeter.enumerate_cosets(relators, FACES)
    extra = relators + [words.parse_word("(R * S^-1)^5"), words.inverse(relators[0]), relators[2]]
    assert todd_coxeter.enumerate_cosets(extra, FACES).perms == reference.perms
    assert todd_coxeter.enumerate_cosets(relators, FACES + [[R, T, R]]).perms == reference.perms


def test_unreduced_words():
    """Words are used as given: a cancelling pair x * x^-1 inside a relator or generator changes nothing.

    The relators from parse_relators are always reduced, so only lists written by hand test this.
    """
    klein = [[S, R], [R, S, -S, R], [T, T], [R, T, R, T]]  # S = R^-1 = R, and T commutes with R
    table = todd_coxeter.enumerate_cosets(klein)
    assert table.perms == ((1, 0, 3, 2), (1, 0, 3, 2), (2, 3, 0, 1))
    _check_table(table, klein)
    relators = todd_coxeter.triangle_relators(3, 5)
    assert todd_coxeter.enumerate_cosets([[R, S, -S, R, R]] + relators[1:]).index == 120
    padded = [w[:1] + [x, -x] + w[1:] for w, x in zip(relators, [S, -T, R, -S, T, -R])]
    for subgroup in [[], FACES]:
        reference = todd_coxeter.enumerate_cosets(relators, subgroup)
        table = todd_coxeter.enumerate_cosets(padded, subgroup)
        assert table.perms == reference.perms
        _check_table(table, padded, subgroup)
    reference = todd_coxeter.enumerate_cosets(relators, FACES)
    assert todd_coxeter.enumerate_cosets(relators, [[R, -S, S], [-T, T, T]]).perms == reference.perms


def test_tetrahedron_faces_table():
    """The standardised table of the four faces of a tetrahedron, worked out by hand.

    Label each face by the opposite vertex, and let R = (1 2 3), S = (1 2 4) and T = (1 2) act on the
    vertices from the right.  They satisfy the six triangle relators of {3,3} and generate S4, of order 24,
    and <R, T> fixes vertex 4, so the cosets are the faces 4, 4 * g, ...  Reading the rows in order, each in
    the columns R, R^-1, S, S^-1, T, T^-1: row 0 (face 4) gives 4, 4, 1, 2, 4, 4, so faces 1 and 2 become
    cosets 1 and 2, and row 1 (face 1) gives 2, 3, ..., so face 3 becomes coset 3.
    """
    table = todd_coxeter.enumerate_cosets(todd_coxeter.triangle_relators(3, 3), FACES)
    assert table.perms == ((0, 2, 3, 1), (1, 2, 0, 3), (0, 2, 1, 3))
    assert repr(table) == "CosetTable(index=4, defined=4, max_live=4)"


def test_map_relators_dual_keeps_the_listed_exponents():
    entry, dual = _map("R2.1"), _map("R2.1*")
    relators = todd_coxeter.map_relators(dual)
    assert relators == todd_coxeter.map_relators(entry)  # the same group
    assert [R] * 3 in relators and [S] * 8 in relators  # R^3 and S^8 of the listed {3,8}, not R^8 and S^3
    assert [R] * 8 not in relators and [S] * 3 not in relators
    assert todd_coxeter.enumerate_cosets(relators).index == 96
    assert todd_coxeter.enumerate_cosets(relators, VERTICES).index == dual.sites == 6
    assert todd_coxeter.enumerate_cosets(relators, FACES).index == entry.sites == 16
    # the dual's own p and q add R^8 to R^3, so R and then S = R^-1 * (R * S) become trivial
    wrong = words.parse_relators(dual.relators) + todd_coxeter.triangle_relators(dual.p, dual.q)
    assert todd_coxeter.enumerate_cosets(wrong).index == 2


@pytest.mark.parametrize("label, order", [("R2.6", 16), ("R3.10", 32), ("R5.12", 64), ("R2.1*", 96), ("R3.1", 336),
                                          ("R3.1*", 336), ("R99.13", 1568), ("R101.25", 1600), ("R99.13*", 1568)])
def test_map_relators_small_maps(label, order):
    """The sites of a map, and of a dual, are the cosets of <R, T> and <S, T> in its group."""
    m = _map(label)
    relators = todd_coxeter.map_relators(m)
    subgroup = VERTICES if m.dual else FACES
    sites = todd_coxeter.enumerate_cosets(relators, subgroup)
    assert sites.index == m.sites == order // (2 * m.p)
    _check_table(sites, relators, subgroup)
    assert todd_coxeter.enumerate_cosets(relators, ROTATIONS).index == 2  # orientable
    if order <= 2000:
        assert todd_coxeter.enumerate_cosets(relators).index == order


def test_map_relators_contents():
    for m in conder._read_table()[::97]:
        conder_words = words.parse_relators(m.relators)
        relators = todd_coxeter.map_relators(m)
        triangle = todd_coxeter.triangle_relators(m.p, m.q)
        first = [w for i, w in enumerate(conder_words) if w not in conder_words[:i]]  # Conder's first, then the rest
        assert relators == first + [w for w in triangle if w not in first]
        assert todd_coxeter.map_relators(m._replace(label=m.label + "*", p=m.q, q=m.p, dual=True)) == relators


def test_triangle_relators():
    assert todd_coxeter.triangle_relators(3, 7) == [[R] * 3, [S] * 7, [T, T], [R, S, R, S], [R, T, R, T], [S, T, S, T]]
    assert todd_coxeter.triangle_relators(np.int64(8), np.int32(1)) == [[R] * 8, [S], [T, T], [R, S, R, S],
                                                                      [R, T, R, T], [S, T, S, T]]


@pytest.mark.parametrize("p, q", [(0, 3), (3, -1), (3.0, 3), (3, 3.5), (True, 3), (3, False), ("3", 3), (None, 3)])
def test_triangle_relators_rejects(p, q):
    with pytest.raises(ValueError, match=r"^\[hypertiling\] Error: the orders p and q of R and S must be positive"):
        todd_coxeter.triangle_relators(p, q)


@pytest.mark.parametrize("max_cosets", [0, -5, True, False, 1.5, 100.0, "10", None])
def test_enumerate_rejects_bad_max_cosets(max_cosets):
    with pytest.raises(ValueError, match=r"^\[hypertiling\] Error: max_cosets must be a positive integer\.$"):
        todd_coxeter.enumerate_cosets([[R]], max_cosets=max_cosets)


def test_enumerate_accepts_numpy():
    relators = [np.array(w) for w in todd_coxeter.triangle_relators(3, 3)]
    table = todd_coxeter.enumerate_cosets(relators, [np.array([R]), (T,)], max_cosets=np.int64(100))
    assert table.perms == todd_coxeter.enumerate_cosets(todd_coxeter.triangle_relators(3, 3), FACES).perms
    assert {type(c) for perm in table.perms for c in perm} == {int}


@pytest.mark.parametrize("relators, subgroup", [([[0]], []), ([[4]], []), ([[R, -4]], []), ([[R, 1.0]], []),
                                                ([["R"]], []), ([[R]], [[None]]), ([[True]], []), ([[R]], [[S, False]]),
                                                ("T^2", [])])
def test_enumerate_rejects_non_letters(relators, subgroup):
    with pytest.raises(ValueError, match="is not a letter"):
        todd_coxeter.enumerate_cosets(relators, subgroup)


def test_enumerate_rejects_non_words():
    with pytest.raises(ValueError, match=r"^\[hypertiling\] Error: 1 is not a word"):
        todd_coxeter.enumerate_cosets([], [R, T])  # <R, T> is [[R], [T]]


@pytest.mark.parametrize("relators, subgroup, name", [(None, [], "relators"), (5, [], "relators"),
                                                      ([[R]], None, "subgroup")])
def test_enumerate_rejects_non_lists(relators, subgroup, name):
    with pytest.raises(ValueError, match=rf"^\[hypertiling\] Error: {name}=\w+ is not a list of words"):
        todd_coxeter.enumerate_cosets(relators, subgroup)


def test_incomplete_table_is_an_internal_error():
    enumeration = todd_coxeter._Enumeration([], [], 10)  # not run, so the row of coset 0 is empty
    with pytest.raises(RuntimeError, match=r"internal error: coset 0 has an undefined entry"):
        enumeration.standardised()


def test_max_cosets_is_keyword_only():
    with pytest.raises(TypeError):
        todd_coxeter.enumerate_cosets([[R]], [], 100)


def test_one_coset():
    table = todd_coxeter.enumerate_cosets([[R], [S], [T]], max_cosets=1)
    assert table == (((0,), (0,), (0,)), 1, 1)
    assert table.index == 1


def test_random_presentations():
    """Random presentations with up to four short relators: every finite result is a valid, standardised table,
    and neither the order of the relators nor lookahead in a tighter table changes it."""
    rng = random.Random(2026)
    finite = 0
    for _ in range(150):
        relators = [words.free_reduce([rng.choice([R, S, T, -R, -S, -T]) for _ in range(rng.randint(2, 10))])
                    for _ in range(rng.randint(2, 4))]
        subgroup = rng.choice([[], [[R]], [[S, T]]])
        try:
            table = todd_coxeter.enumerate_cosets(relators, subgroup, max_cosets=3000)
        except RuntimeError:
            continue
        finite += 1
        _check_table(table, relators, subgroup)
        shuffled = rng.sample(relators, len(relators))
        assert todd_coxeter.enumerate_cosets(shuffled, subgroup).perms == table.perms
        if table.max_live > table.index + 1:
            try:
                squeezed = todd_coxeter.enumerate_cosets(relators, subgroup, max_cosets=table.max_live - 1)
            except RuntimeError:
                continue
            assert squeezed.perms == table.perms
    assert finite > 50


# --- Step 5: enumeration sweep over Conder's data (slow) ----------------------

# The elements of a map's group (cosets of the trivial subgroup) are enumerated only up to this order.
SWEEP_MAX_ORDER = 2000
# The slow sweep runs in chunks of genera, each taking one to two minutes, so that a failure names a range of
# genera and a chunk can be rerun on its own, for example with pytest -m slow -k "genus-2-80".
SWEEP_GENERA = [(2, 110), (111, 140), (141, 165), (166, 185), (186, 205), (206, 225), (226, 245), (246, 301)]
# If set, the slow sweep writes one tab-separated line per enumeration to <PBC_SWEEP_LOG>/enumeration_genus_<a>-<b>.tsv.
SWEEP_LOG = os.environ.get("PBC_SWEEP_LOG")


class _Run(NamedTuple):
    """One coset enumeration of the sweep."""

    label: str
    run: str  # faces, vertices, rotations, faces_conder_only or elements
    expected: int  # the index the subgroup must have
    index: int  # 0 if the enumeration gave up
    defined: int
    max_live: int
    seconds: float
    rst: int  # order of the permutation of R * S * T on the cosets (0 if the enumeration gave up)


@pytest.fixture(scope="module")
def maps():
    """The listed maps, as ConderMap records."""
    return conder._read_table()


def _permutation_order(perm):
    order, seen = 1, [False] * len(perm)
    for c in range(len(perm)):
        length = 0
        while not seen[c]:
            seen[c] = True
            c = perm[c]
            length += 1
        order = math.lcm(order, length or 1)
    return order


def _closes(table, relators, subgroup):
    """Every relator traces a closed loop from every coset, and every subgroup generator fixes coset 0.

    This is the same check as in _check_table, but it maps all cosets at once, one letter at a time, which is
    fast enough for the sweep.
    """
    columns = dict(zip((R, S, T), table.perms))
    columns.update(zip((-R, -S, -T), _inverses(table)))
    identity = list(range(table.index))
    for w in relators:
        cosets = identity
        for x in w:
            column = columns[x]
            cosets = [column[c] for c in cosets]
        if cosets != identity:
            return False
    for w in subgroup:
        coset = 0
        for x in w:
            coset = columns[x][coset]
        if coset != 0:
            return False
    return True


def _sweep_entry(m):
    """Enumerate the cosets of <R, T>, <S, T> and <R, S> in the group of a listed map, those of <R, T> with
    Conder's relators alone (without the triangle relators), and the elements if the order is at most
    SWEEP_MAX_ORDER.

    Returns the runs and a list of problems.  There is none if every index is as expected, every table is
    valid for all relators of map_relators (the triangle relators included), Conder's relators alone give the
    same table of faces, the dual record has the same relators (so the cosets of <S, T> are the sites of the
    dual item), and the order of R * S * T is the Petrie length (on the elements; on other cosets it divides it).
    """
    relators = todd_coxeter.map_relators(m)
    problems = []
    if todd_coxeter.map_relators(conder._dual(m)) != relators:
        problems.append(f"{m.label}: the dual record has other relators")
    jobs = [("faces", relators, FACES, m.order // (2 * m.p)),
            ("vertices", relators, VERTICES, m.order // (2 * m.q)),
            ("rotations", relators, ROTATIONS, 2),
            ("faces_conder_only", words.parse_relators(m.relators), FACES, m.order // (2 * m.p))]
    if m.order <= SWEEP_MAX_ORDER:
        jobs.append(("elements", relators, [], m.order))
    runs, perms = [], {}
    for run, used, subgroup, expected in jobs:
        start = time.perf_counter()
        try:
            table = todd_coxeter.enumerate_cosets(used, subgroup)
        except RuntimeError as error:
            runs.append(_Run(m.label, run, expected, 0, 0, 0, time.perf_counter() - start, 0))
            problems.append(f"{m.label} {run}: {error}")
            continue
        seconds = time.perf_counter() - start
        r, s, t = table.perms
        rst = _permutation_order([t[s[r[c]]] for c in range(table.index)])
        runs.append(_Run(m.label, run, expected, table.index, table.defined, table.max_live, seconds, rst))
        perms[run] = table.perms
        if table.index != expected:
            problems.append(f"{m.label} {run}: index {table.index}, expected {expected}")
        if not _closes(table, relators, subgroup):
            problems.append(f"{m.label} {run}: the table is not valid")
        if m.petrie % rst or (run == "elements" and rst != m.petrie):
            problems.append(f"{m.label} {run}: R * S * T has order {rst}, but the Petrie length is {m.petrie}")
    if "faces" in perms and "faces_conder_only" in perms and perms["faces"] != perms["faces_conder_only"]:
        problems.append(f"{m.label}: Conder's relators alone give another table of faces")
    return runs, problems


def _report(problems):
    return f"{len(problems)} problems:\n" + "\n".join(problems[:20])


def test_sweep_chunks_cover_every_genus(maps):
    genera = [g for lo, hi in SWEEP_GENERA for g in range(lo, hi + 1)]
    assert genera == list(range(2, 302)) == sorted({m.genus for m in maps})


def test_enumeration_subset(maps):
    """The checks of the slow sweep on a random subset of the listed maps."""
    sample = random.Random(5).sample(maps, 40)
    problems = []
    for m in sample:
        runs, entry_problems = _sweep_entry(m)
        assert [r.run for r in runs][:4] == ["faces", "vertices", "rotations", "faces_conder_only"]
        assert len(runs) == 4 + (m.order <= SWEEP_MAX_ORDER)
        problems += entry_problems
    assert sum(m.order <= SWEEP_MAX_ORDER for m in sample) >= 10
    assert not problems, _report(problems)


def test_sweep_entry_reports_problems(maps, monkeypatch):
    """_sweep_entry finds nothing wrong with the Klein quartic, but notices a wrong Petrie length, a wrong index
    and a table of faces that differs without the triangle relators."""
    (m,) = [m for m in maps if m.label == "R3.1"]
    runs, problems = _sweep_entry(m)
    assert problems == []
    # on the 2 cosets of <R, S>, R and S act trivially and T swaps them
    assert [(r.run, r.expected, r.index, r.rst) for r in runs] == [
        ("faces", 56, 56, 8), ("vertices", 24, 24, 8), ("rotations", 2, 2, 2), ("faces_conder_only", 56, 56, 8),
        ("elements", 336, 336, 8)]
    _, problems = _sweep_entry(m._replace(petrie=7))
    assert problems == [f"R3.1 {run}: R * S * T has order {rst}, but the Petrie length is 7" for run, rst in
                        [("faces", 8), ("vertices", 8), ("rotations", 2), ("faces_conder_only", 8), ("elements", 8)]]
    map_relators = todd_coxeter.map_relators
    monkeypatch.setattr(todd_coxeter, "map_relators", lambda m: map_relators(m) + [[R]])  # PGL(2,7) collapses to <T>
    _, problems = _sweep_entry(m)
    for problem in ["R3.1 faces: index 1, expected 56", "R3.1 elements: index 2, expected 336",
                    "R3.1 faces_conder_only: the table is not valid",
                    "R3.1: Conder's relators alone give another table of faces"]:
        assert problem in problems


@pytest.mark.parametrize("label, petrie", [("R2.6", 2), ("R3.1", 8)])
def test_petrie_length_is_the_order_of_rst(maps, label, petrie):
    (m,) = [m for m in maps if m.label == label]
    runs, problems = _sweep_entry(m)
    assert problems == []
    assert (m.petrie, runs[-1].run, runs[-1].rst) == (petrie, "elements", petrie)


def test_largest_maps_enumerate_in_seconds(maps):
    """The largest lattices, 4,096 sites, are the faces of the two maps of order 24,576."""
    most = max(m.sites for m in maps)
    largest = [m for m in maps if m.sites == most]
    assert [(m.label, m.sites, m.order) for m in largest] == [("R257.1", 4096, 24576), ("R257.2", 4096, 24576)]
    for m in largest:
        start = time.perf_counter()
        assert todd_coxeter.enumerate_cosets(todd_coxeter.map_relators(m), FACES).index == 4096
        assert time.perf_counter() - start < 10


@pytest.mark.slow
@pytest.mark.parametrize("genera", SWEEP_GENERA, ids=lambda g: f"genus-{g[0]}-{g[1]}")
def test_enumeration_sweep(maps, genera):
    """Every listed map of these genera passes the checks of _sweep_entry."""
    lo, hi = genera
    chunk = [m for m in maps if lo <= m.genus <= hi]
    runs, problems = [], []
    for m in chunk:
        entry_runs, entry_problems = _sweep_entry(m)
        runs += entry_runs
        problems += entry_problems
    if SWEEP_LOG:
        path = Path(SWEEP_LOG) / f"enumeration_genus_{lo}-{hi}.tsv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            f.write("\t".join(_Run._fields) + "\n")
            f.writelines("\t".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in r) + "\n" for r in runs)
    assert len(runs) == 4 * len(chunk) + sum(m.order <= SWEEP_MAX_ORDER for m in chunk)
    assert not problems, _report(problems)
