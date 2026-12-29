"""Calculator for the answer step: the model writes expressions, this file does the arithmetic.

The answer contains blocks of named steps, and uses the results by name:

    <CALC>
    net_assets = 5,40,000 + 60,000 - 30,000   # Net assets acquired [2]
    nci = net_assets * 20%                    # Non-controlling interest
    </CALC>
    Minority interest is {{nci}}.

render() replaces each block with the worked steps and each {{...}} with its value. evaluate() is a
small parser of its own, never Python's eval: numbers, + - * / (also − × ÷), postfix %, parentheses
and round(x) / round(x, n). Anything else raises CalcError. Names never reach it: render() puts the
earlier results in as numbers first. Values are exact fractions, rounded only for display.
"""
from __future__ import annotations

import re
from fractions import Fraction

MAX_CHARS = 2000
MAX_DEPTH = 40
MAX_BITS = 512               # size limit of a value's numerator / denominator

_TOKEN = re.compile(r"\s*(?:(?P<num>\d{1,3}(?:,\d{2,3})*,\d{3}(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
                    r"|(?P<round>round\b)|(?P<op>[-+*/%(),]))")
_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
# Haiku also writes a block as a CALC line and a code fence, or as a ```calc fence.
_FENCED = re.compile(r"(?:^[ \t*#]*CALC[ \t*:]*\n\s*```\w*|^[ \t]*```calc)[ \t]*\n(.*?)(?:^[ \t]*```[ \t]*$|\Z)", re.I | re.S | re.M)
_BLOCK_OR_USE = re.compile(r"<CALC>(?P<block>.*?)(?:</CALC>|\Z)|\{\{(?P<use>[^{}]*)\}\}", re.I | re.S)


class CalcError(ValueError):
    pass


def _tokens(expr: str) -> list[tuple[str, str]]:
    if len(expr) > MAX_CHARS:
        raise CalcError("expression too long")
    expr = expr.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/").replace("₹", " ")
    out, pos = [], 0
    while expr[pos:].strip():
        m = _TOKEN.match(expr, pos)
        if not m:
            raise CalcError(f"not arithmetic: {expr[pos:].strip()[:30]!r}")
        out.append((m.lastgroup, m.group(m.lastgroup)))
        pos = m.end()
    if any(a == b == ("op", "*") or a == b == ("op", "/") for a, b in zip(out, out[1:])):
        raise CalcError("** and // are not allowed")
    return out


def _half_up(x: Fraction, n: int) -> Fraction:
    scaled = abs(x) * 10 ** n + Fraction(1, 2)
    return (1 if x >= 0 else -1) * Fraction(scaled.numerator // scaled.denominator, 10 ** n)


def evaluate(expr: str) -> Fraction:
    """Value of an arithmetic expression. a% is a/100. CalcError for anything that is not arithmetic."""
    toks, i, depth = _tokens(expr), 0, 0

    def peek():
        return toks[i][1] if i < len(toks) else None

    def take(want=None):
        nonlocal i
        if i >= len(toks) or (want and toks[i][1] != want):
            raise CalcError(f"expected {want or 'a number'} in {expr.strip()[:60]!r}")
        i += 1
        return toks[i - 1]

    def ok(v: Fraction) -> Fraction:
        if max(v.numerator.bit_length(), v.denominator.bit_length()) > MAX_BITS:
            raise CalcError("number too large")
        return v

    def total():
        v = product()
        while peek() in ("+", "-"):
            v = ok(v + product()) if take()[1] == "+" else ok(v - product())
        return v

    def product():
        v = signed()
        while peek() in ("*", "/"):
            if take()[1] == "*":
                v = ok(v * signed())
            else:
                d = signed()
                if d == 0:
                    raise CalcError("division by zero")
                v = ok(v / d)
        return v

    def signed():
        nonlocal depth
        depth += 1
        if depth > MAX_DEPTH:
            raise CalcError("expression nested too deeply")
        if peek() in ("+", "-"):
            v = signed() if take()[1] == "+" else -signed()
        else:
            v = atom()
            while peek() == "%":
                take()
                v = v / 100
        depth -= 1
        return v

    def atom():
        kind, text = take()
        if kind == "num":
            return ok(Fraction(text.replace(",", "")))
        if kind == "round":
            take("(")
            v, n = total(), 0
            if peek() == ",":
                take()
                kind, text = take()
                if kind != "num" or not text.isdigit() or int(text) > 6:
                    raise CalcError("round() takes 0 to 6 decimals")
                n = int(text)
            take(")")
            return _half_up(v, n)
        if text == "(":
            v = total()
            take(")")
            return v
        raise CalcError(f"unexpected {text!r} in {expr.strip()[:60]!r}")

    v = total()
    if i != len(toks):
        raise CalcError(f"unexpected {peek()!r} in {expr.strip()[:60]!r}")
    return v


def fmt(v: Fraction) -> str:
    """Indian digit grouping, at most 2 decimals (4 below 1): 1457200 -> 14,57,200."""
    places = 4 if 0 < abs(v) < 1 else 2
    digits = f"{int(abs(_half_up(v, places)) * 10 ** places):0{places + 1}d}"
    whole, frac = digits[:-places], digits[-places:].rstrip("0")
    head, tail = whole[:-3], whole[-3:]
    while head:
        head, tail = head[:-2], head[-2:] + "," + tail
    text = tail + ("." + frac if frac else "")
    return "-" + text if v < 0 and text != "0" else text


def _with_names(expr: str, names: dict[str, Fraction], show: bool = False) -> str:
    def sub(m):
        n = m.group(0)
        if n.lower() == "round":
            return n.lower()
        if n not in names:
            raise CalcError(f"unknown name {n!r}")
        v = names[n]
        if show:
            return f"({fmt(v)})" if v < 0 else fmt(v)
        return f"({v.numerator}/{v.denominator})"
    return re.sub(_NAME, sub, expr)


def _step(line: str, names: dict[str, Fraction], stats: dict) -> str:
    """One block line, 'name = expression  # note', as '- Name = expression = value (note)'."""
    body, _, note = line.partition("#")
    note = note.strip()
    parts = [p.strip() for p in body.strip().strip("-•*` ").split("=")]
    name = parts[0] if len(parts) > 1 else ""
    expr = parts[1] if len(parts) > 1 else parts[0]
    label = name.replace("_", " ").strip().capitalize()
    stats["calcs"] += 1
    try:
        if name and not re.fullmatch(_NAME, name):
            raise CalcError(f"bad name {name[:30]!r}")
        v = evaluate(_with_names(expr, names))
        # The model's own "= 123" after the expression is dropped: the value here is the one computed.
        shown = _with_names(expr, names, show=True).replace("*", "×").replace("/", "÷")
    except CalcError as exc:
        stats["errors"].append(f"{line.strip()[:120]}: {exc}")
        return f"- {label or 'Step'}: {expr} [not computed]" + (f" ({note})" if note else "")
    if name:
        names[name] = v
    plain = re.fullmatch(r"[\d,.₹\s]+", shown)
    text = fmt(v) if plain else f"{re.sub(r'\s+', ' ', shown)} = {fmt(v)}"
    return "- " + (f"{label} = " if label else "") + text + (f" ({note})" if note else "")


def render(text: str) -> tuple[str, dict]:
    """The answer with every block and {{...}} worked out, and {"calcs", "uses", "errors"}.
    A step that cannot be evaluated stays visible as [not computed]; it is never guessed."""
    stats: dict = {"calcs": 0, "uses": 0, "errors": []}
    names: dict[str, Fraction] = {}
    text = _FENCED.sub(lambda m: f"<CALC>\n{m.group(1)}</CALC>", text)
    pieces, uses, pos = [], [], 0
    for m in _BLOCK_OR_USE.finditer(text):
        pieces.append(text[pos:m.start()])
        pos = m.end()
        if m.group("block") is not None:
            lines = [ln for ln in m.group("block").splitlines() if ln.strip(" `") and not ln.strip().startswith("#")]
            pieces.append("\n".join(_step(ln, names, stats) for ln in lines))
        else:                                    # filled in below; the value as of here, if known
            uses.append((len(pieces), m.group("use"), dict(names)))
            pieces.append("")
    pieces.append(text[pos:])
    for at, use, so_far in uses:
        stats["uses"] += 1
        for known in (so_far, names):            # a summary at the top may use a later step
            try:
                pieces[at] = fmt(evaluate(_with_names(use, known)))
                break
            except CalcError as exc:
                error = str(exc)
        else:
            stats["errors"].append(f"{{{{{use[:80]}}}}}: {error}")
            pieces[at] = "[not computed]"
    return "".join(pieces), stats
