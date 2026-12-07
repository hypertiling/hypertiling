"""Words in the generators R, S and T, and a parser for Conder's relators.

Conder gives the automorphism group of each map by defining relators in
Magma's syntax over three generators: R (rotation about a face), S (rotation
about a vertex) and T (a reflection).  For R99.13, for example::

    T^2, (R * S)^2, (R * T)^2, (S * T)^2, R^8, (R * S^-2 * R)^2, (R * S^-1)^4, ...

A word is a list of nonzero ints, one per letter: 1, 2 and 3 stand for R, S
and T, and -1, -2 and -3 for their inverses.  The parser returns freely
reduced words, in which no letter stands next to its inverse.

The parser understands

- a generator ``X`` and its powers ``X^n`` and ``X^-n``,
- products ``u * v``, where ``^`` binds more tightly than ``*``,
- parentheses ``(w)`` and their powers ``(w)^n`` and ``(w)^-n``,
- commutators ``(u, v)``, which mean u^-1 * v^-1 * u * v as in Magma,

and ignores whitespace between tokens (but not inside a number: ``R^1 2`` is
an error).  Parentheses may nest up to 100 deep, and exponents have at most
6 digits.  Conder's lists need far less: their parentheses are never nested,
their largest exponent is 604, and their only commutator is ``(R, S)``.
"""

import operator
import re
from itertools import groupby

GENERATORS = "RST"

_LETTERS = {name: i + 1 for i, name in enumerate(GENERATORS)}
# A token is a generator, a number (in ASCII digits; \d would match others too),
# a symbol, or any other character, which the parser then rejects.
_TOKEN = re.compile(r"\s*([RST]|[0-9]+|[-^*(),]|\S)")
# Limits far above Conder's lists, so that absurd input gets a ValueError
# instead of a RecursionError or OverflowError.
_MAX_DEPTH = 100
_MAX_EXPONENT_DIGITS = 6


def free_reduce(word):
    """Cancel letters that stand next to their inverse until no such pair is left.

    >>> free_reduce([1, 2, -2, -1, 3])
    [3]
    """
    reduced = []
    for letter in word:
        if reduced and reduced[-1] == -letter:
            reduced.pop()
        else:
            reduced.append(letter)
    return reduced


def inverse(word):
    """Return the inverse of a word: its letters inverted, in reverse order."""
    return [-letter for letter in reversed(word)]


def _multiply(u, v):
    """Extend the freely reduced word u in place by the freely reduced word v."""
    i = 0
    while u and i < len(v) and u[-1] == -v[i]:
        u.pop()
        i += 1
    u.extend(v[i:])


def _power(word, n):
    """w^n for a freely reduced word w and any integer n."""
    if n < 0:
        word, n = inverse(word), -n
    if word and word[0] == -word[-1]:  # not cyclically reduced: the copies of w cancel where they meet
        return free_reduce(word * n)
    return word * n


def _commutator(u, v):
    """Magma's commutator (u, v) = u^-1 * v^-1 * u * v."""
    return free_reduce(inverse(u) + inverse(v) + u + v)


class _Parser:
    """Recursive-descent parser over the tokens of one string.

    The grammar, with whitespace allowed between tokens::

        word   := factor ("*" factor)*
        factor := atom ("^" ["-"] digits)?
        atom   := "R" | "S" | "T" | "(" word ")" | "(" word "," word ")"
    """

    def __init__(self, text):
        self.text = text
        self.tokens = _TOKEN.findall(text) + [""]  # "" marks the end
        self.i = 0
        self.depth = 0  # number of open parentheses

    def expected(self, what):
        """The error for an unexpected next token, with its position in the text."""
        token = self.tokens[self.i]
        pos = [m.start(1) for m in _TOKEN.finditer(self.text)][self.i] if token else len(self.text)
        found = repr(token) if token else "the end"
        return ValueError(f"[hypertiling] Error: cannot parse {self.text!r} at position {pos}: "
                          f"expected {what}, found {found}")

    def peek(self):
        return self.tokens[self.i]

    def take(self, token):
        """Consume the next token if it is ``token``, and say whether it was."""
        if self.tokens[self.i] == token:
            self.i += 1
            return True
        return False

    def finish(self, what):
        if self.peek():
            raise self.expected(what)

    def word(self):
        word = self.factor()
        while self.take("*"):
            _multiply(word, self.factor())
        return word

    def factor(self):
        token = self.peek()
        if token in _LETTERS:
            self.i += 1
            word = [_LETTERS[token]]
        elif token == "(":
            if self.depth == _MAX_DEPTH:
                raise self.expected(f"R, S or T (parentheses nest at most {_MAX_DEPTH} deep)")
            self.i += 1
            self.depth += 1
            word = self.word()
            if self.take(","):
                word = _commutator(word, self.word())
                if not self.take(")"):
                    raise self.expected("'*' or ')'")
            elif not self.take(")"):
                raise self.expected("'*', ',' or ')'")
            self.depth -= 1
        else:
            raise self.expected("R, S, T or '('")
        if self.take("^"):
            sign = -1 if self.take("-") else 1
            digits = self.peek()
            if not (digits.isascii() and digits.isdigit()):  # isdigit alone accepts other digits, such as "٣"
                raise self.expected("an integer exponent")
            if len(digits) > _MAX_EXPONENT_DIGITS:
                raise self.expected(f"an exponent of at most {_MAX_EXPONENT_DIGITS} digits")
            self.i += 1
            word = _power(word, sign * int(digits))
        return word


def parse_word(text):
    """Parse one word in Conder's syntax.

    Parameters
    ----------
    text : str
        A word such as ``"R * S^-2 * T"``, ``"(R * S^-1)^4"`` or
        ``"(R, S)"``.  Whitespace between tokens is ignored, and an empty or
        all-whitespace string is the empty word.

    Returns
    -------
    list of int
        The freely reduced word: 1, 2, 3 for R, S, T and -1, -2, -3 for their
        inverses.

    Raises
    ------
    ValueError
        If text is not a single word in this syntax, or if it nests
        parentheses more than 100 deep or has an exponent of more than 6
        digits.

    Examples
    --------
    >>> parse_word("(R, S)")
    [-1, -2, 1, 2]
    >>> parse_word("(R * S^-2)^2")
    [1, -2, -2, 1, -2, -2]
    """
    parser = _Parser(text)
    word = parser.word() if parser.peek() else []
    parser.finish("'*' or the end")
    return word


def parse_relators(text):
    """Parse a list of relators separated by commas, such as ``ConderMap.relators``.

    Commas inside parentheses belong to commutators; all others separate
    relators.

    Parameters
    ----------
    text : str
        Relators in Conder's syntax, without the enclosing brackets.

    Returns
    -------
    list of list of int
        One freely reduced word per relator, in the given order; no relators
        for an empty or all-whitespace string.

    Raises
    ------
    ValueError
        If text is not such a list, for instance if a relator is missing
        between two commas, or if a relator exceeds the limits of
        :func:`parse_word`.

    Examples
    --------
    >>> parse_relators("T^2, (R, S), R^-5")
    [[3, 3], [-1, -2, 1, 2], [-1, -1, -1, -1, -1]]
    """
    parser = _Parser(text)
    relators = []
    if parser.peek():
        relators.append(parser.word())
        while parser.take(","):
            relators.append(parser.word())
    parser.finish("'*', ',' or the end")
    return relators


def _as_letter(letter):
    """Return a letter as an int, raising ValueError unless it is one of 1, 2, 3, -1, -2, -3."""
    try:
        if isinstance(letter, bool):  # True would pass as 1
            raise TypeError
        value = operator.index(letter)  # also accepts numpy integers, but not floats such as 1.0
    except TypeError:
        value = None
    if value not in (1, 2, 3, -1, -2, -3):
        raise ValueError(f"[hypertiling] Error: {letter!r} is not a letter; "
                         "use 1, 2, 3 for R, S, T and -1, -2, -3 for their inverses.")
    return value


def format_word(word):
    """Write a word in Conder's syntax.

    Each run of one letter becomes a power, and the factors are joined by
    ``" * "`` as in Conder's lists.  The word is written as given, without
    reducing it, and ``parse_word(format_word(w)) == w`` for every freely
    reduced word w.  The empty word gives the empty string.

    Raises
    ------
    ValueError
        If a letter is not one of 1, 2, 3, -1, -2, -3.

    Examples
    --------
    >>> format_word([1, -2, -2, 3])
    'R * S^-2 * T'
    """
    factors = []
    for letter, run in groupby(map(_as_letter, word)):
        exponent = sum(1 for _ in run) * (1 if letter > 0 else -1)
        name = GENERATORS[abs(letter) - 1]
        factors.append(name if exponent == 1 else f"{name}^{exponent}")
    return " * ".join(factors)
