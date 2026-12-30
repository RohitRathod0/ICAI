"""plain_text.from_latex: formulas become plain text, everything else stays as it is."""
import pytest

from plain_text import from_latex


@pytest.mark.parametrize("latex, plain", [
    (r"$2,50,000 \times 10\% \times \frac{6}{12} = ₹ 12,500$", "2,50,000 × 10% × 6/12 = ₹ 12,500"),
    (r"* Profit = **$\mathbf{11.49\% \text{ p.a.}}$** [2]", "* Profit = **11.49% p.a.** [2]"),
    (r"$$\text{EIR} = 11\% + \frac{20,00,000 - 19,70,000}{60,747} \times 1\%$$", "EIR = 11% + (20,00,000 - 19,70,000)/60,747 × 1%"),
    (r"\(\frac{\text{Return}}{15\%}\) [1][3]", "Return/15% [1][3]"),
    (r"$\left(\dfrac{\text{Return}}{15\%}\right)$", "(Return/15%)"),
    (r"$\sum_{t=1}^{4} \frac{2,20,000}{(1+r)^t}$", "Σ(t=1 to 4) 2,20,000/(1+r)^t"),
    (r"$\text{₹}24,00,000 + \text{₹}30,00,000$", "₹24,00,000 + ₹30,00,000"),
    (r"EOQ = $\sqrt{\frac{2AO}{C}}$", "EOQ = √(2AO/C)"),
    (r"\frac{\frac{1}{2}}{3} and x^{\frac{1}{2}}", "(1/2)/3 and x^(1/2)"),
    (r"4 \text{ years} \approx 12\%", "4  years ≈ 12%"),
    ("\\[\n\\text{EPS} = \\frac{50}{10}\n\\]\nNext", "EPS = 50/10\nNext"),
    ("$$\\begin{aligned} a &= 1 \\\\ b &= 2 \\end{aligned}$$", "a = 1\nb = 2"),
    (r"$\$500 \times 2 = \$1,000$", "$500 × 2 = $1,000"),
    (r"The EIR ($r$) is 80\%.", "The EIR (r) is 80%."),
])
def test_latex_becomes_plain_text(latex, plain):
    assert from_latex(latex) == plain


@pytest.mark.parametrize("text", [
    "", "Goodwill is ₹50,000 [2]. **Bold**, `code`, a_b, {x}, 12% | table |", "It costs $5 and $10, or US$ 200 to US$ 300.",
    "Between $5/$6 and $7.", "AS 14 [1][4]\n\n- item\n  - sub [3]"])
def test_text_without_latex_is_unchanged(text):
    assert from_latex(text) == text


def test_prices_survive_next_to_a_formula():
    assert from_latex(r"Price $50 and $60. So $50 \times 2 = 100$ [1].") == "Price $50 and $60. So 50 × 2 = 100 [1]."
