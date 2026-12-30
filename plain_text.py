"""Turn LaTeX in a model's answer into plain text: $\\frac{15}{115}$ -> 15/115, 12\\% \\times 3 -> 12% × 3.

The page shows markdown, not LaTeX, and Gemini writes LaTeX in many numerical answers even when told
not to. Text without LaTeX comes back unchanged. A dollar sign is removed only when it is one of a pair
around a formula, so "$5 and $10" and "US$ 200" stay. Citations like [2] are never touched.

    python plain_text.py < answer.md
"""
from __future__ import annotations

import re

_SYMBOLS = {
    "times": "×", "div": "÷", "cdot": "·", "ast": "*", "pm": "±", "mp": "∓", "approx": "≈", "simeq": "≈", "sim": "~",
    "ne": "≠", "neq": "≠", "le": "≤", "leq": "≤", "leqslant": "≤", "ge": "≥", "geq": "≥", "geqslant": "≥", "lt": "<",
    "gt": ">", "equiv": "≡", "propto": "∝", "infty": "∞", "sum": "Σ", "prod": "Π", "partial": "∂",
    "to": "→", "rightarrow": "→", "longrightarrow": "→", "Rightarrow": "⇒", "implies": "⇒", "iff": "⇔",
    "leftarrow": "←", "Leftrightarrow": "⇔", "therefore": "∴", "because": "∵", "checkmark": "✓",
    "ldots": "...", "dots": "...", "cdots": "...", "bullet": "•", "circ": "°",
    "rupee": "₹", "pounds": "£", "euro": "€",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "Delta": "Δ", "epsilon": "ε", "theta": "θ", "lambda": "λ",
    "mu": "μ", "pi": "π", "rho": "ρ", "sigma": "σ", "Sigma": "Σ", "tau": "τ", "phi": "φ", "omega": "ω", "Omega": "Ω",
    "quad": " ", "qquad": " ", "hline": "", "limits": "", "displaystyle": "", "left": "", "right": "", "big": "",
    "Big": "", "bigg": "", "Bigg": "", "min": "min", "max": "max", "log": "log", "ln": "ln", "exp": "exp",
}
_WRAPPERS = ("text", "textbf", "textit", "textrm", "mathbf", "mathrm", "mathit", "mathsf", "boldsymbol", "bm", "mbox",
             "operatorname", "underline", "overline", "boxed", "underbrace", "cancel")
_ARG = r"\s*\{([^{}]*)\}"
_WRAP_RE = re.compile(rf"\\(?:{'|'.join(_WRAPPERS)}){_ARG}")
_FRAC_RE = re.compile(rf"\\[dtc]?frac{_ARG}{_ARG}|\\[dtc]?frac\s*(\d)\s*(\d)")
_SQRT_RE = re.compile(rf"\\sqrt(?:\[([^\]]*)\])?{_ARG}")
_SUM_RE = re.compile(r"\\(sum|prod)(?:\\limits)?\s*_\{([^{}]*)\}\s*\^(?:\{([^{}]*)\}|(\w))\s*")
_SCRIPT_RE = re.compile(r"([\^_])\{([^{}]*)\}")
_SYMBOL_RE = re.compile(rf"\\({'|'.join(sorted(_SYMBOLS, key=len, reverse=True))})(?![A-Za-z])")
_ENV_RE = re.compile(r"\\begin\{(\w+\*?)\}(?:\{[^{}]*\}|\[[^\]]*\])?(.*?)\\end\{\1\}", re.S)
# $...$ on one line. The spacing rule keeps prices apart: in "$5 and $10" the second $ follows a space.
_INLINE_RE = re.compile(r"(?<![\w\\$])\$(?=[^\s$])([^$\n]*?[^\s$\\])\$(?![\w$])")
_INLINE_SPACED_RE = re.compile(r"(?<![\w\\$])\$ ([^$\n]*\\[^$\n]*) \$(?![\w$])")
_HAS_LATEX_RE = re.compile(r"\\[A-Za-z(\[%$&#]|\$[^$]+\$")
_DOLLAR, _OPEN, _CLOSE = "\ue000", "\ue001", "\ue002"          # \$ \{ \} while the rest is converted


def _operand(s: str) -> str:
    """Brackets only where a/b would otherwise read wrongly."""
    s = s.strip()
    return s if re.fullmatch(r"[\w₹.,%]*", s) or re.fullmatch(r"\([^()]*\)(\^\w+)?", s) else f"({s})"


def _frac(m: re.Match) -> str:
    num, den = (m.group(1), m.group(2)) if m.group(1) is not None else (m.group(3), m.group(4))
    before, after = m.string[:m.start()][-1:], m.string[m.end():][:1]
    return (" " if before.isalnum() else "") + f"{_operand(num)}/{_operand(den)}" + (" " if after.isalnum() or after == "(" else "")


def _sqrt(m: re.Match) -> str:
    root, x = m.group(1), _operand(m.group(2))
    return f"{x}^(1/{root})" if root else f"√{x}"


def _env(m: re.Match) -> str:
    aligned = not re.match(r"(array|tabular|cases|\w*matrix)", m.group(1))
    rows = [re.sub(r"\s*&\s*", " " if aligned else "  ", r).strip() for r in re.split(r"\\\\(?:\[[^\]]*\])?", m.group(2))]
    return "\n".join(r for r in rows if r)


def _commands(s: str) -> str:
    """LaTeX commands -> plain text; the innermost braces first, so nested commands work."""
    s = s.replace(r"\$", _DOLLAR).replace(r"\{", _OPEN).replace(r"\}", _CLOSE)
    s = re.sub(r"\\(?:left|right)\s*\.", "", s)
    s = re.sub(r"\\([%&#])", r"\1", s)
    s = re.sub(r"(?<!\\)\\[,;:! ](?=\S)", " ", s)
    s = _SUM_RE.sub(lambda m: f"{_SYMBOLS[m.group(1)]}({m.group(2)} to {m.group(3) or m.group(4)}) ", s)
    s = _SYMBOL_RE.sub(lambda m: _SYMBOLS[m.group(1)], s)
    while True:
        new = _WRAP_RE.sub(r"\1", s)
        new = _SCRIPT_RE.sub(lambda m: m.group(1) + (m.group(2) if re.fullmatch(r"\w*", m.group(2)) else f"({m.group(2)})"), new)
        new = _SQRT_RE.sub(_sqrt, _FRAC_RE.sub(_frac, new))
        if new == s:
            break
        s = new
    return _ENV_RE.sub(_env, s)


def _restore(s: str) -> str:
    return s.replace(_DOLLAR, "$").replace(_OPEN, "{").replace(_CLOSE, "}")


def _math(m: re.Match) -> str:
    """The inside of $...$, \\(...\\), $$...$$ or \\[...\\]: also drops leftover braces and unknown commands."""
    s = _commands(m.group(1).strip())
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s).replace(r"\\", "\n")
    s = re.sub(r"[{}]", "", s)
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def _inline(m: re.Match) -> str:
    """$...$ on one line, unless it is two prices: "$10, or US$" has words but no formula."""
    s = m.group(1)
    prices = s[0].isdigit() and re.search(r"[A-Za-z]{2}", s) and "\\" not in s and "=" not in s
    return m.group(0) if prices else _math(m)


def from_latex(text: str) -> str:
    if not text or not _HAS_LATEX_RE.search(text):
        return text
    # escaped signs first: "\$" must not look like the start of a formula
    s = text.replace(r"\$", _DOLLAR)
    s = re.sub(r"\$\$(.+?)\$\$", _math, s, flags=re.S)
    s = re.sub(r"\\\[(.+?)\\\]", _math, s, flags=re.S)
    s = re.sub(r"\\\((.+?)\\\)", _math, s, flags=re.S)
    s = _INLINE_SPACED_RE.sub(_math, _INLINE_RE.sub(_inline, s))
    return _restore(_commands(s))                       # commands written outside any $...$


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    print(from_latex(sys.stdin.read()), end="")
