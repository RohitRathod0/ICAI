"""The answer step's calculator: exact arithmetic, and nothing but arithmetic."""
from fractions import Fraction as F

import pytest

import calc


@pytest.mark.parametrize("expr, want", [
    ("2 + 3 * 4", 14), ("(2 + 3) × 4", 20), ("10 ÷ 4", F(5, 2)), ("10 − 4 − 3", 3), ("-5 + 2", -3),
    ("100 / 10 / 2", 5), ("18%", F(18, 100)), ("₹ 1,50,000 * 18%", 27000), ("(5 + 5)%", F(1, 10)),
    ("4,32,000 + 1,234.50", F("433234.5")), ("12,345", 12345), ("0.1 + 0.2", F(3, 10)), (".5 * 2", 1),
    ("round(2.5)", 3), ("round(-2.5)", -3), ("round(100/3, 2)", F("33.33")), ("round(5,2)", 5),
    ("round(1,00,000 / 3)", 33333), ("-(3 - 5)", 2), ("2 * -3", -6),
])
def test_evaluate(expr, want):
    assert calc.evaluate(expr) == want


@pytest.mark.parametrize("expr", [
    "", "   ", "__import__('os').system('dir')", "os.getcwd()", "open('x')", "abs(-1)", "max(1, 2)", "x + 1",
    "2 ** 3", "2 * * 3", "7 // 2", "7 % 2", "1 if 1 else 2", "1 == 1", "1 < 2", "[1, 2]", "{1}", "'1'", "1; 2",
    "1, 2", "1 2", "lambda: 1", "1e9", "0x10", "1_000", "5 lakhs", "1 +", "* 2", "(1 + 2", "1 + 2)", "()",
    "1 / 0", "1 / (2 - 2)", "round", "round()", "round(1, 2, 3)", "round(1, -1)", "round(1, 99)",
    "round(1, 1+1)", "roundx(1)", "1 & 2", "~1", "1 @ 2", "1 := 2", "\\x31", "1\\n+1#", "1.2.3",
    "(" * 60 + "1" + ")" * 60, "-" * 60 + "1", "1+" * 2000 + "1", "9" * 400, "*".join(["9" * 60] * 10),
])
def test_evaluate_rejects_everything_else(expr):
    with pytest.raises(calc.CalcError):
        calc.evaluate(expr)


@pytest.mark.parametrize("v, want", [
    (1457200, "14,57,200"), (F("433234.5"), "4,33,234.5"), (999, "999"), (1000, "1,000"), (0, "0"),
    (-13360, "-13,360"), (F(5, 42), "0.119"), (F(100, 3), "33.33"), (F(-1, 10 ** 9), "0"), (12500000, "1,25,00,000"),
])
def test_fmt(v, want):
    assert calc.fmt(F(v)) == want


def test_render_names_blocks_and_uses():
    text = ("Goodwill is {{goodwill}}.\n<CALC>\nshare = 5,70,000 * 80%  # Art's share [2]\n"
            "goodwill = 4,32,000 - share = 999  # wrong own total is ignored\n</CALC>\n| NCI | {{5,70,000 * 20%}} |")
    out, st = calc.render(text)
    assert out == ("Goodwill is -24,000.\n- Share = 5,70,000 × 80% = 4,56,000 (Art's share [2])\n"
                   "- Goodwill = 4,32,000 - 4,56,000 = -24,000 (wrong own total is ignored)\n| NCI | 1,14,000 |")
    assert st == {"calcs": 2, "uses": 2, "errors": []}


def test_render_keeps_exact_values_between_steps():
    out, _ = calc.render("<CALC>\na = 1 / 3\nb = a * 3\nc = 0 - b\nd = 5 - c\n</CALC>")
    assert "- B = 0.3333 × 3 = 1\n" in out and out.endswith("- D = 5 - (-1) = 6")


def test_render_reports_what_it_cannot_compute():
    out, st = calc.render("<CALC>\na = missing + 1\nb = open('x')\nc = a + 1\n</CALC>\n{{a}} {{nope}}")
    assert out.count("[not computed]") == 5 and len(st["errors"]) == 5


def test_render_unclosed_block_and_plain_text():
    assert calc.render("x\n<CALC>\na = 1 + 1")[0] == "x\n- A = 1 + 1 = 2"
    plain = "No figures [1]. A set {x} and 5%."
    assert calc.render(plain) == (plain, {"calcs": 0, "uses": 0, "errors": []})


def test_render_uses_latest_value_at_that_point():
    assert calc.render("<CALC>\nx = 1\n</CALC>{{x}}<CALC>\nx = 2\n</CALC>{{x}}")[0] == "- X = 11- X = 22"


@pytest.mark.parametrize("block", ["CALC\n```\na = 1 + 1\n```\n", "**CALC**\n\n```text\na = 1 + 1\n```\n", "```calc\na = 1 + 1\n```\n"])
def test_render_fenced_blocks(block):
    assert calc.render("x\n" + block + "is {{a}}") == ("x\n- A = 1 + 1 = 2\nis 2", {"calcs": 1, "uses": 1, "errors": []})
    code = "```python\na = 1\n```"
    assert calc.render(code)[0] == code
