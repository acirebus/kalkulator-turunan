"""Pure symbolic logic module for Derivative & Piecewise Differentiability Calculator."""

from __future__ import annotations

import io
import re
import tokenize
from dataclasses import dataclass, field
from typing import Literal

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

X = sp.Symbol("x", real=True)

_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_SAFE_GLOBAL_DICT = {
    "__builtins__": {},
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Add": sp.Add,
    "Mul": sp.Mul,
    "Pow": sp.Pow,
}

_SUPERSCRIPTS = str.maketrans({
    "⁰": "^0",
    "¹": "^1",
    "²": "^2",
    "³": "^3",
    "⁴": "^4",
    "⁵": "^5",
    "⁶": "^6",
    "⁷": "^7",
    "⁸": "^8",
    "⁹": "^9",
    "−": "-",
    "–": "-",
    "—": "-",
    "×": "*",
    "·": "*",
    "÷": "/",
})

_PREFIX_RE = re.compile(
    r"^\s*(?:[fgh]\s*\(\s*x\s*\)|y)\s*=\s*", re.IGNORECASE
)


class ValidationError(ValueError):
    """Raised when user input violates syntactic or mathematical constraints."""


@dataclass
class DerivativeResult:
    """Structured output for Menu A (First Derivative Calculator)."""

    raw_input: str
    rule_type: Literal["polynomial", "product", "quotient"]
    rule_label: str
    formula_latex: str
    fx_expr: sp.Expr
    fx_latex: str
    derivative_expr: sp.Expr
    derivative_latex: str
    steps_latex: list[tuple[str, str]]
    undefined_points: list[sp.Expr] = field(default_factory=list)
    domain_note_latex: str = r"x \in \mathbb{R}"
    domain_explanation: str = "Fungsi dan turunannya terdefinisi untuk seluruh bilangan real."
    u_expr: sp.Expr | None = None
    v_expr: sp.Expr | None = None
    u_prime: sp.Expr | None = None
    v_prime: sp.Expr | None = None


@dataclass
class PiecewiseResult:
    """Structured output for Menu B (Piecewise Differentiability Checker)."""

    left_raw: str
    right_raw: str
    a_raw: str
    left_expr: sp.Expr
    right_expr: sp.Expr
    a_val: sp.Expr
    f_a: sp.Expr
    limit_left: sp.Expr
    limit_right: sp.Expr
    is_continuous: bool
    left_deriv_expr: sp.Expr
    right_deriv_expr: sp.Expr
    left_branch_slope: sp.Expr
    right_branch_slope: sp.Expr
    formal_left_deriv: sp.Expr
    formal_right_deriv: sp.Expr
    is_differentiable: bool
    status_title: str
    reason_summary: str
    reason_detail: str
    steps: list[tuple[str, str, str]]


def _preprocess_text(raw: str, strip_fn_prefix: bool = True) -> str:
    if raw is None or not raw.strip():
        raise ValidationError("Ekspresi tidak boleh kosong.")
    text = raw.strip().translate(_SUPERSCRIPTS)
    if strip_fn_prefix:
        text = _PREFIX_RE.sub("", text).strip()
    if not text:
        raise ValidationError("Ekspresi fungsi setelah tanda '=' tidak boleh kosong.")
    if "," in text:
        raise ValidationError(
            "Gunakan tanda titik (.) sebagai pemisah desimal, bukan koma (,)."
        )
    return text


def _validate_tokens(text: str, allow_x: bool = True) -> str:
    """Validate tokens strictly before calling SymPy's parse_expr."""
    allowed_ops = {"+", "-", "*", "/", "^", "**", "(", ")"}
    tokens: list[tuple[int, str]] = []

    try:
        gen = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in gen:
            if tok.type in (
                tokenize.ENCODING,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.ENDMARKER,
                tokenize.INDENT,
                tokenize.DEDENT,
            ):
                continue
            if tok.type == tokenize.NUMBER:
                tokens.append((tokenize.NUMBER, tok.string))
            elif tok.type == tokenize.NAME:
                if tok.string.lower() == "x":
                    if not allow_x:
                        raise ValidationError(
                            "Nilai titik sambung a harus berupa konstanta real, bukan ekspresi dengan variabel x."
                        )
                    tokens.append((tokenize.NAME, "x"))
                else:
                    raise ValidationError(
                        f"Simbol atau fungsi '{tok.string}' tidak didukung. "
                        "Gunakan hanya ekspresi aljabar polinomial dengan variabel x."
                    )
            elif tok.type == tokenize.OP:
                if tok.string not in allowed_ops:
                    raise ValidationError(
                        f"Operator atau karakter '{tok.string}' tidak diizinkan."
                    )
                tokens.append((tokenize.OP, tok.string))
            else:
                raise ValidationError(
                    f"Karakter atau token '{tok.string}' tidak valid dalam ekspresi matematika."
                )
    except tokenize.TokenError as exc:
        raise ValidationError(
            "Format tanda kurung atau penulisan ekspresi tidak valid."
        ) from exc

    if not tokens:
        raise ValidationError("Ekspresi tidak boleh kosong.")

    normalized_parts: list[str] = []
    for idx, (ttype, tval) in enumerate(tokens):
        if idx > 0:
            ptype, pval = tokens[idx - 1]
            if ptype == tokenize.NAME and ttype == tokenize.NUMBER:
                raise ValidationError(
                    f"Penulisan 'x {tval}' tidak jelas. Gunakan 'x^{tval}' untuk pangkat atau '{tval}x' untuk koefisien."
                )
            prev_is_val = ptype in (tokenize.NUMBER, tokenize.NAME) or (
                ptype == tokenize.OP and pval == ")"
            )
            curr_is_val = ttype in (tokenize.NUMBER, tokenize.NAME) or (
                ttype == tokenize.OP and tval == "("
            )
            if prev_is_val and curr_is_val:
                normalized_parts.append("*")
        normalized_parts.append(tval)

    return "".join(normalized_parts)


def _safe_parse_expr(raw_text: str, allow_x: bool = True) -> tuple[sp.Expr, str]:
    """Safely parse algebraic text via sympy_parser.parse_expr without evaluate=True."""
    validated_text = _validate_tokens(raw_text, allow_x=allow_x)
    try:
        expr = parse_expr(
            validated_text,
            local_dict={"x": X},
            global_dict=_SAFE_GLOBAL_DICT,
            transformations=_TRANSFORMS,
            evaluate=False,
        )
    except ZeroDivisionError as exc:
        raise ValidationError("Pembagian dengan nol tidak diperbolehkan.") from exc
    except Exception as exc:
        raise ValidationError(
            "Sintaks ekspresi tidak valid. Periksa kembali operator dan tanda kurung Anda."
        ) from exc

    if not isinstance(expr, sp.Basic):
        raise ValidationError("Ekspresi matematika tidak valid.")

    if expr.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise ValidationError("Pembagian dengan nol tidak diperbolehkan.")

    extra_symbols = expr.free_symbols - {X}
    if extra_symbols:
        names = ", ".join(sorted(str(s) for s in extra_symbols))
        raise ValidationError(
            f"Variabel '{names}' tidak didukung. Gunakan hanya variabel x."
        )

    if expr.atoms(sp.Function):
        raise ValidationError(
            "Fungsi non-polinomial (seperti sin, cos, log, exp, sqrt) tidak didukung."
        )

    # Convert floating point literals to exact Rationals while preserving structure
    float_atoms = list(expr.atoms(sp.Float))
    if float_atoms:
        expr = expr.xreplace({f: sp.Rational(str(f)) for f in float_atoms})

    _validate_algebraic_powers(expr, has_slash="/" in validated_text)
    return expr, validated_text


def _validate_algebraic_powers(expr: sp.Expr, has_slash: bool) -> None:
    """Reject variable exponents, fractional exponents, or explicit negative exponents."""
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow):
            base, exp = node.args
            if exp.has(X):
                raise ValidationError(
                    "Pangkat dengan variabel x (fungsi eksponensial) tidak didukung."
                )
            try:
                exp_val = sp.simplify(exp)
            except Exception as exc:
                raise ValidationError("Eksponen tidak valid.") from exc

            if not exp_val.is_Integer:
                raise ValidationError(
                    "Pangkat harus berupa bilangan bulat non-negatif (0, 1, atau 2)."
                )
            exp_int = int(exp_val)
            # parse_expr(..., evaluate=False) represents A / B as Mul(A, Pow(B, -1))
            if exp_int < 0:
                if exp_int == -1 and has_slash:
                    continue
                raise ValidationError(
                    "Pangkat negatif tidak didukung pada polinomial. Gunakan bentuk hasil bagi u(x)/v(x) jika ingin pembagian polinomial."
                )
            if base.has(X) and exp_int > 2:
                raise ValidationError(
                    f"Pangkat x^{exp_int} melebihi batas maksimal derajat 2."
                )


def _check_polynomial(expr: sp.Expr, max_degree: int = 2) -> tuple[bool, int]:
    """Return (is_polynomial_within_max_degree, degree)."""
    try:
        expanded = sp.expand(expr)
    except ZeroDivisionError as exc:
        raise ValidationError("Pembagian dengan nol tidak diperbolehkan.") from exc

    if expanded.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise ValidationError("Pembagian dengan nol tidak diperbolehkan.")

    if not expanded.has(X):
        return True, 0

    try:
        poly = sp.Poly(expanded, X)
    except sp.PolynomialError:
        return False, -1

    deg = int(poly.total_degree())
    return deg <= max_degree, deg


def _wrap_paren_latex(expr: sp.Expr) -> str:
    tex = sp.latex(expr)
    expanded = sp.expand(expr)
    if isinstance(expanded, sp.Add) or expanded.could_extract_minus_sign():
        return rf"\left({tex}\right)"
    return tex


def _format_power_rule_steps(
    expr: sp.Expr, label: str = "f"
) -> tuple[sp.Expr, list[tuple[str, str]]]:
    """Generate step-by-step LaTeX derivation for a polynomial of degree <= 2."""
    expanded = sp.expand(expr)
    deriv = sp.diff(expanded, X)

    poly = sp.Poly(expanded, X) if expanded.has(X) else None
    a = poly.nth(2) if poly is not None else sp.Integer(0)
    b = poly.nth(1) if poly is not None else sp.Integer(0)
    c = poly.nth(0) if poly is not None else expanded

    steps: list[tuple[str, str]] = []
    if sp.latex(expr) != sp.latex(expanded):
        steps.append(
            ("Jabarkan bentuk polinomial", rf"{label}(x) = {sp.latex(expanded)}")
        )

    term_deriv_parts: list[str] = []
    power_applied_parts: list[str] = []

    def _signed_term(coeff: sp.Expr, inner_tex: str, is_first: bool) -> str:
        if is_first:
            return inner_tex if coeff > 0 else f"-{inner_tex}"
        return f"+ {inner_tex}" if coeff > 0 else f"- {inner_tex}"

    if a != 0:
        abs_a = sp.Abs(a)
        term_tex = r"x^2" if abs_a == 1 else rf"{sp.latex(abs_a)}x^2"
        d_tex = rf"\frac{{d}}{{dx}}\left[{term_tex}\right]"
        term_deriv_parts.append(_signed_term(a, d_tex, is_first=True))
        applied = r"2x^{2-1}" if abs_a == 1 else rf"{sp.latex(abs_a)} \cdot 2x^{{2-1}}"
        power_applied_parts.append(_signed_term(a, applied, is_first=True))

    if b != 0:
        is_first = len(term_deriv_parts) == 0
        abs_b = sp.Abs(b)
        term_tex = "x" if abs_b == 1 else rf"{sp.latex(abs_b)}x"
        d_tex = rf"\frac{{d}}{{dx}}\left[{term_tex}\right]"
        term_deriv_parts.append(_signed_term(b, d_tex, is_first=is_first))
        applied = r"1 \cdot x^{1-1}" if abs_b == 1 else rf"{sp.latex(abs_b)} \cdot 1x^{{1-1}}"
        power_applied_parts.append(_signed_term(b, applied, is_first=is_first))

    if c != 0 or len(term_deriv_parts) == 0:
        is_first = len(term_deriv_parts) == 0
        abs_c = sp.Abs(c)
        d_tex = rf"\frac{{d}}{{dx}}\left[{sp.latex(abs_c)}\right]"
        term_deriv_parts.append(
            _signed_term(c if c != 0 else sp.Integer(1), d_tex, is_first=is_first)
        )
        power_applied_parts.append(
            _signed_term(c if c != 0 else sp.Integer(1), "0", is_first=is_first)
        )

    steps.append(
        ("Diferensiasi per suku", rf"{label}'(x) = {' '.join(term_deriv_parts)}")
    )
    steps.append(
        ("Terapkan aturan pangkat", rf"{label}'(x) = {' '.join(power_applied_parts)}")
    )
    steps.append(("Hasil akhir sederhana", rf"{label}'(x) = {sp.latex(deriv)}"))
    return deriv, steps


def _collect_mul_factors(expr: sp.Expr) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """Split an unevaluated Mul/Pow expression into numerator and denominator factors."""
    args = expr.args if isinstance(expr, sp.Mul) else (expr,)
    num_factors: list[sp.Expr] = []
    den_factors: list[sp.Expr] = []

    for arg in args:
        if isinstance(arg, sp.Pow) and arg.exp.is_Integer and int(arg.exp) < 0:
            power = -int(arg.exp)
            den_factors.append(arg.base if power == 1 else arg.base**power)
        elif isinstance(arg, sp.Mul):
            sub_num, sub_den = _collect_mul_factors(arg)
            num_factors.extend(sub_num)
            den_factors.extend(sub_den)
        else:
            num_factors.append(arg)

    return num_factors, den_factors


def solve_first_derivative(raw_expr: str) -> DerivativeResult:
    """Parse, validate, classify, and differentiate Menu A expressions."""
    preprocessed = _preprocess_text(raw_expr, strip_fn_prefix=True)
    expr, _ = _safe_parse_expr(preprocessed, allow_x=True)

    if isinstance(expr, (sp.Mul, sp.Pow)):
        num_factors, den_factors = _collect_mul_factors(expr)

        # Form 3: Quotient of two polynomials u(x) / v(x)
        if den_factors:
            if len(den_factors) > 1:
                raise ValidationError(
                    "Bentuk hasil bagi hanya mendukung satu penyebut polinomial, contoh: (x + 1)/(x - 2)."
                )

            v_raw = den_factors[0]
            num_consts = [f for f in num_factors if not f.has(X)]
            num_polys = [f for f in num_factors if f.has(X)]

            if len(num_polys) > 1:
                raise ValidationError(
                    "Ekspresi mencampurkan hasil kali dan hasil bagi. Gunakan tepat satu pembilang polinomial dan satu penyebut polinomial, contoh: (x + 1)/(x - 2)."
                )

            const_num = sp.Integer(1)
            for c in num_consts:
                const_num *= c
            u_raw = const_num * (num_polys[0] if num_polys else sp.Integer(1))

            u_ok, u_deg = _check_polynomial(u_raw, max_degree=2)
            v_ok, v_deg = _check_polynomial(v_raw, max_degree=2)

            if not u_ok or not v_ok:
                if u_deg > 2 or v_deg > 2:
                    max_found = max(u_deg, v_deg)
                    raise ValidationError(
                        f"Polinomial pada pembilang atau penyebut berderajat {max_found}, melebihi batas maksimal derajat 2."
                    )
                raise ValidationError(
                    "Pada bentuk hasil bagi, pembilang dan penyebut masing-masing harus berupa polinomial berderajat maksimal 2."
                )

            u_expr = sp.expand(u_raw)
            v_expr = sp.expand(v_raw)

            if sp.simplify(v_expr) == 0:
                raise ValidationError("Penyebut tidak boleh bernilai nol.")

            # Pure constant fraction like 1/2 -> treat as constant polynomial (Form 1)
            if not u_expr.has(X) and not v_expr.has(X):
                const_val = u_expr / v_expr
                deriv, steps = _format_power_rule_steps(const_val)
                return DerivativeResult(
                    raw_input=raw_expr,
                    rule_type="polynomial",
                    rule_label="Aturan Pangkat (Polinomial Tunggal)",
                    formula_latex=r"\frac{d}{dx}(x^n) = n x^{n-1}",
                    fx_expr=const_val,
                    fx_latex=sp.latex(const_val),
                    derivative_expr=deriv,
                    derivative_latex=sp.latex(deriv),
                    steps_latex=steps,
                )

            u_prime = sp.diff(u_expr, X)
            v_prime = sp.diff(v_expr, X)

            expanded_num = sp.expand(u_prime * v_expr - u_expr * v_prime)
            v_sq_tex = rf"{_wrap_paren_latex(v_expr)}^2"
            deriv_unsimplified = expanded_num / (v_expr**2)
            deriv_simplified = sp.cancel(deriv_unsimplified)

            roots_set = sp.solveset(v_expr, X, sp.S.Reals)
            undefined_points = sorted(list(roots_set), key=lambda r: float(r.evalf()))

            if undefined_points:
                neq_list = ", ".join(rf"x \neq {sp.latex(pt)}" for pt in undefined_points)
                domain_note_latex = neq_list
                roots_str = ", ".join(sp.latex(pt) for pt in undefined_points)
                domain_explanation = (
                    f"Penyebut v(x) = 0 saat x = {roots_str}. Oleh karena itu, fungsi f(x) "
                    f"dan turunannya f'(x) tidak terdefinisi pada titik tersebut ({neq_list})."
                )
            else:
                domain_note_latex = r"x \in \mathbb{R}"
                if v_deg == 2:
                    v_poly = sp.Poly(v_expr, X)
                    disc = v_poly.nth(1) ** 2 - 4 * v_poly.nth(2) * v_poly.nth(0)
                    domain_explanation = (
                        f"Penyebut merupakan kuadrat dengan diskriminan D = {sp.latex(disc)} < 0, "
                        "sehingga tidak memiliki akar real (v(x) ≠ 0 untuk semua x ∈ ℝ)."
                    )
                else:
                    domain_explanation = (
                        "Penyebut bernilai konstan tak nol sehingga terdefinisi untuk semua x ∈ ℝ."
                    )

            fx_latex = rf"\frac{{{sp.latex(u_expr)}}}{{{sp.latex(v_expr)}}}"
            steps: list[tuple[str, str]] = [
                (
                    "Identifikasi pembilang u(x) dan penyebut v(x)",
                    rf"u(x) = {sp.latex(u_expr)}, \quad v(x) = {sp.latex(v_expr)}",
                ),
                (
                    "Hitung turunan u'(x) dan v'(x)",
                    rf"u'(x) = {sp.latex(u_prime)}, \quad v'(x) = {sp.latex(v_prime)}",
                ),
                (
                    "Substitusi ke rumus aturan hasil bagi",
                    rf"f'(x) = \frac{{{_wrap_paren_latex(u_prime)}{_wrap_paren_latex(v_expr)} - {_wrap_paren_latex(u_expr)}{_wrap_paren_latex(v_prime)}}}{{{v_sq_tex}}}",
                ),
                (
                    "Jabarkan pembilang",
                    rf"f'(x) = \frac{{{sp.latex(expanded_num)}}}{{{v_sq_tex}}}",
                ),
            ]

            _, den_c = sp.fraction(deriv_simplified)
            if sp.expand(den_c - sp.expand(v_expr**2)) != 0:
                if undefined_points:
                    steps.append(
                        (
                            "Penyederhanaan akhir (dengan syarat domain tetap)",
                            rf"f'(x) = {sp.latex(deriv_simplified)}, \quad \text{{untuk }} {domain_note_latex}",
                        )
                    )
                else:
                    steps.append(
                        ("Penyederhanaan akhir", rf"f'(x) = {sp.latex(deriv_simplified)}")
                    )
                final_deriv_expr = deriv_simplified
                final_deriv_latex = sp.latex(deriv_simplified)
            else:
                final_deriv_expr = deriv_unsimplified
                final_deriv_latex = rf"\frac{{{sp.latex(expanded_num)}}}{{{v_sq_tex}}}"

            if undefined_points:
                steps.append(
                    (
                        "Titik tidak terdefinisi (pembuat nol penyebut v(x) = 0)",
                        rf"{sp.latex(v_expr)} = 0 \implies {domain_note_latex}",
                    )
                )
            else:
                steps.append(
                    (
                        "Pemeriksaan pembuat nol penyebut",
                        rf"{sp.latex(v_expr)} \neq 0 \quad \forall x \in \mathbb{{R}}",
                    )
                )

            return DerivativeResult(
                raw_input=raw_expr,
                rule_type="quotient",
                rule_label="Aturan Hasil Bagi",
                formula_latex=r"\left(\frac{u}{v}\right)' = \frac{u'v - uv'}{v^2}, \quad v(x) \neq 0",
                fx_expr=u_expr / v_expr,
                fx_latex=fx_latex,
                derivative_expr=final_deriv_expr,
                derivative_latex=final_deriv_latex,
                steps_latex=steps,
                undefined_points=undefined_points,
                domain_note_latex=domain_note_latex,
                domain_explanation=domain_explanation,
                u_expr=u_expr,
                v_expr=v_expr,
                u_prime=u_prime,
                v_prime=v_prime,
            )

        # Form 2: Product of two polynomials u(x) * v(x)
        if isinstance(expr, sp.Mul):
            const_prod = sp.Integer(1)
            poly_factors: list[sp.Expr] = []

            for f_expr in num_factors:
                is_poly, deg = _check_polynomial(f_expr, max_degree=2)
                if not is_poly:
                    if deg > 2:
                        raise ValidationError(
                            f"Salah satu faktor polinomial berderajat {deg}, melebihi batas maksimal derajat 2."
                        )
                    raise ValidationError(
                        "Setiap faktor pada bentuk hasil kali harus berupa polinomial berderajat maksimal 2."
                    )
                if deg == 0:
                    const_prod *= f_expr
                else:
                    poly_factors.append(sp.expand(f_expr))

            if len(poly_factors) > 2:
                raise ValidationError(
                    "Ekspresi memiliki lebih dari dua faktor polinomial bervariabel x. "
                    "Masukkan tepat hasil kali dua polinomial, contoh: (2x + 1)(x - 3)."
                )

            if len(poly_factors) == 2:
                u_expr = sp.expand(const_prod * poly_factors[0])
                v_expr = sp.expand(poly_factors[1])
                u_prime = sp.diff(u_expr, X)
                v_prime = sp.diff(v_expr, X)

                substituted_tex = (
                    rf"{_wrap_paren_latex(u_prime)}{_wrap_paren_latex(v_expr)}"
                    rf" + {_wrap_paren_latex(u_expr)}{_wrap_paren_latex(v_prime)}"
                )
                part1_exp = sp.expand(u_prime * v_expr)
                part2_exp = sp.expand(u_expr * v_prime)
                deriv_final = sp.expand(part1_exp + part2_exp)

                steps = [
                    (
                        "Identifikasi komponen u(x) dan v(x)",
                        rf"u(x) = {sp.latex(u_expr)}, \quad v(x) = {sp.latex(v_expr)}",
                    ),
                    (
                        "Hitung turunan u'(x) dan v'(x)",
                        rf"u'(x) = {sp.latex(u_prime)}, \quad v'(x) = {sp.latex(v_prime)}",
                    ),
                    ("Substitusi ke rumus aturan hasil kali", rf"f'(x) = {substituted_tex}"),
                    (
                        "Jabarkan masing-masing suku hasil kali",
                        rf"f'(x) = \left({sp.latex(part1_exp)}\right) + \left({sp.latex(part2_exp)}\right)",
                    ),
                    ("Penyederhanaan akhir", rf"f'(x) = {sp.latex(deriv_final)}"),
                ]

                return DerivativeResult(
                    raw_input=raw_expr,
                    rule_type="product",
                    rule_label="Aturan Hasil Kali",
                    formula_latex=r"(uv)' = u'v + uv'",
                    fx_expr=sp.Mul(u_expr, v_expr, evaluate=False),
                    fx_latex=rf"{_wrap_paren_latex(u_expr)}{_wrap_paren_latex(v_expr)}",
                    derivative_expr=deriv_final,
                    derivative_latex=sp.latex(deriv_final),
                    steps_latex=steps,
                    u_expr=u_expr,
                    v_expr=v_expr,
                    u_prime=u_prime,
                    v_prime=v_prime,
                )

    # Form 1: Single polynomial (including monomials like 4x^2 or sums like 4x^2 + 3x - 2)
    is_poly, deg = _check_polynomial(expr, max_degree=2)
    if not is_poly:
        if deg > 2:
            raise ValidationError(
                f"Polinomial berderajat {deg}, melebihi batas maksimal derajat 2."
            )
        raise ValidationError(
            "Bentuk fungsi tidak dikenali. Gunakan salah satu dari 3 bentuk (derajat maks. 2): "
            "(1) Polinomial tunggal, (2) Hasil kali dua polinomial, atau (3) Hasil bagi dua polinomial."
        )

    poly_expr = sp.expand(expr)
    deriv, steps = _format_power_rule_steps(poly_expr)
    return DerivativeResult(
        raw_input=raw_expr,
        rule_type="polynomial",
        rule_label="Aturan Pangkat (Polinomial Tunggal)",
        formula_latex=r"\frac{d}{dx}(x^n) = n x^{n-1}",
        fx_expr=poly_expr,
        fx_latex=sp.latex(poly_expr),
        derivative_expr=deriv,
        derivative_latex=sp.latex(deriv),
        steps_latex=steps,
    )


def _parse_polynomial_branch(raw: str, branch_name: str) -> sp.Expr:
    preprocessed = _preprocess_text(raw, strip_fn_prefix=True)
    expr, _ = _safe_parse_expr(preprocessed, allow_x=True)
    is_poly, deg = _check_polynomial(expr, max_degree=2)
    if not is_poly:
        if deg > 2:
            raise ValidationError(
                f"{branch_name} memiliki derajat {deg}. Cabang fungsi harus berupa polinomial linear atau kuadrat (maksimal derajat 2)."
            )
        raise ValidationError(
            f"{branch_name} harus berupa fungsi polinomial (konstan, linear, atau kuadrat)."
        )
    return sp.expand(expr)


def _parse_real_constant(raw: str) -> sp.Expr:
    preprocessed = _preprocess_text(raw, strip_fn_prefix=False)
    expr, _ = _safe_parse_expr(preprocessed, allow_x=False)
    try:
        val = sp.simplify(expr)
    except ZeroDivisionError as exc:
        raise ValidationError("Pembagian dengan nol pada titik sambung a tidak diperbolehkan.") from exc
    if val.has(sp.zoo, sp.oo, -sp.oo, sp.nan) or val.has(X) or not val.is_real:
        raise ValidationError("Nilai titik sambung a harus berupa bilangan real.")
    return val


def _format_limit_val(val: sp.Expr) -> str:
    if val is sp.oo:
        return r"+\infty"
    if val is -sp.oo:
        return r"-\infty"
    if val is sp.zoo:
        return r"\text{tidak ada (tak terdefinisi)}"
    return sp.latex(val)


def analyze_piecewise(
    left_raw: str, right_raw: str, a_raw: str
) -> PiecewiseResult:
    """Analyze continuity and differentiability of a 2-branch piecewise polynomial at x = a."""
    left_expr = _parse_polynomial_branch(left_raw, "Cabang kiri (x < a)")
    right_expr = _parse_polynomial_branch(right_raw, "Cabang kanan (x ≥ a)")
    a_val = _parse_real_constant(a_raw)

    a_tex = sp.latex(a_val)

    f_a = sp.simplify(right_expr.subs(X, a_val))
    limit_left = sp.limit(left_expr, X, a_val, dir="-")
    limit_right = sp.limit(right_expr, X, a_val, dir="+")
    is_continuous = bool(
        sp.simplify(limit_left - limit_right) == 0
        and sp.simplify(limit_right - f_a) == 0
    )

    left_deriv_expr = sp.diff(left_expr, X)
    right_deriv_expr = sp.diff(right_expr, X)
    left_branch_slope = sp.simplify(left_deriv_expr.subs(X, a_val))
    right_branch_slope = sp.simplify(right_deriv_expr.subs(X, a_val))

    h = sp.Symbol("h", real=True)
    formal_left_deriv = sp.limit(
        (left_expr.subs(X, a_val + h) - f_a) / h, h, 0, dir="-"
    )
    formal_right_deriv = sp.limit(
        (right_expr.subs(X, a_val + h) - f_a) / h, h, 0, dir="+"
    )

    is_differentiable = is_continuous and bool(
        sp.simplify(left_branch_slope - right_branch_slope) == 0
    )

    steps: list[tuple[str, str, str]] = [
        (
            f"1. Nilai Fungsi f({a_tex})",
            rf"f({a_tex}) = \left. \left({sp.latex(right_expr)}\right) \right|_{{x={a_tex}}} = {sp.latex(f_a)}",
            f"Karena x = {a_tex} termasuk dalam interval cabang kanan (x ≥ {a_tex}), evaluasi menggunakan rumus cabang kanan.",
        )
    ]

    cont_symbol = "=" if is_continuous else r"\neq"
    cont_status_tex = r"\text{Kontinu}" if is_continuous else r"\text{Tidak Kontinu}"
    limit_tex = (
        rf"\lim_{{x \to {a_tex}^-}} f(x) = \lim_{{x \to {a_tex}^-}} \left({sp.latex(left_expr)}\right) = {sp.latex(limit_left)}"
        + r" \\ "
        + rf"\lim_{{x \to {a_tex}^+}} f(x) = \lim_{{x \to {a_tex}^+}} \left({sp.latex(right_expr)}\right) = {sp.latex(limit_right)}"
        + r" \\ "
        + rf"\lim_{{x \to {a_tex}^-}} f(x) {cont_symbol} \lim_{{x \to {a_tex}^+}} f(x) \implies \text{{Status: }} {cont_status_tex} \text{{ di }} x = {a_tex}"
    )
    cont_explain = (
        f"Limit kiri ({sp.latex(limit_left)}), limit kanan ({sp.latex(limit_right)}), "
        f"dan nilai fungsi f({a_tex}) = {sp.latex(f_a)} semuanya sama, sehingga fungsi kontinu di x = {a_tex}."
        if is_continuous
        else f"Limit kiri ({sp.latex(limit_left)}) tidak sama dengan limit kanan ({sp.latex(limit_right)}), "
        f"sehingga terjadi diskontinuitas loncat (fungsi tidak kontinu di x = {a_tex})."
    )
    steps.append(
        (
            f"2. Limit Kiri, Limit Kanan, dan Kontinuitas di x = {a_tex}",
            limit_tex,
            cont_explain,
        )
    )

    if is_continuous:
        deriv_tex = (
            rf"f'_{{1}}(x) = {sp.latex(left_deriv_expr)} \implies f'_-({a_tex}) = {sp.latex(left_branch_slope)}"
            + r" \\ "
            + rf"f'_{{2}}(x) = {sp.latex(right_deriv_expr)} \implies f'_+({a_tex}) = {sp.latex(right_branch_slope)}"
        )
        deriv_explain = (
            f"Karena fungsi kontinu di x = {a_tex}, turunan kiri dan kanan dapat dihitung dari turunan masing-masing cabang. "
            f"Didapat f'_-({a_tex}) = f'_+({a_tex}) = {sp.latex(left_branch_slope)}."
            if is_differentiable
            else f"Turunan kiri f'_-({a_tex}) = {sp.latex(left_branch_slope)} berbeda dengan "
            f"turunan kanan f'_+({a_tex}) = {sp.latex(right_branch_slope)}."
        )
    else:
        deriv_tex = (
            rf"f'_-({a_tex}) = \lim_{{h \to 0^-}} \frac{{f({a_tex}+h) - f({a_tex})}}{{h}} = {_format_limit_val(formal_left_deriv)} \text{{ (tidak ada)}}"
            + r" \\ "
            + rf"f'_+({a_tex}) = \lim_{{h \to 0^+}} \frac{{f({a_tex}+h) - f({a_tex})}}{{h}} = {_format_limit_val(formal_right_deriv)}"
            + r" \\ "
            + rf"\text{{(Gradien cabang: }} f'_{{1}}({a_tex}) = {sp.latex(left_branch_slope)}, \; f'_{{2}}({a_tex}) = {sp.latex(right_branch_slope)}\text{{)}}"
        )
        deriv_explain = (
            f"Karena fungsi tidak kontinu di x = {a_tex}, limit definisi turunan kiri divergen "
            f"({_format_limit_val(formal_left_deriv)}) sehingga f'_-({a_tex}) tidak ada, "
            f"meskipun gradien turunan cabang masing-masing adalah {sp.latex(left_branch_slope)} dan {sp.latex(right_branch_slope)}."
        )

    steps.append(
        (
            f"3. Turunan Kiri f'_-({a_tex}) dan Turunan Kanan f'_+({a_tex})",
            deriv_tex,
            deriv_explain,
        )
    )

    if is_differentiable:
        status_title = f"Diferensiabel di x = {a_tex}"
        reason_summary = (
            f"Fungsi kontinu di x = {a_tex} dan turunan kiri sama dengan turunan kanan "
            f"(f'_-({a_tex}) = f'_+({a_tex}) = {sp.latex(left_branch_slope)})."
        )
        reason_detail = (
            f"Dengan demikian, f'({a_tex}) ada dan bernilai {sp.latex(left_branch_slope)}. "
            "Kedua cabang tersambung secara mulus (smooth) tanpa sudut tajam."
        )
    elif not is_continuous:
        status_title = f"Tidak diferensiabel di x = {a_tex}"
        reason_summary = (
            f"Fungsi tidak kontinu di x = {a_tex} karena limit kiri ≠ limit kanan "
            f"({sp.latex(limit_left)} ≠ {sp.latex(limit_right)})."
        )
        extra = ""
        if sp.simplify(left_branch_slope - right_branch_slope) == 0:
            extra = (
                f" Meskipun gradien kedua cabang di sekitar x = {a_tex} kebetulan sama "
                f"({sp.latex(left_branch_slope)}), fungsi tetap tidak diferensiabel karena grafiknya terputus."
            )
        reason_detail = (
            "Teorema dasar kalkulus menyatakan bahwa kontinuitas merupakan syarat perlu bagi diferensiabilitas. "
            f"Karena fungsi diskontinu di x = {a_tex}, fungsi otomatis tidak diferensiabel di titik tersebut.{extra}"
        )
    else:
        status_title = f"Tidak diferensiabel di x = {a_tex}"
        reason_summary = (
            f"Fungsi kontinu di x = {a_tex}, tetapi turunan kiri ≠ turunan kanan "
            f"({sp.latex(left_branch_slope)} ≠ {sp.latex(right_branch_slope)})."
        )
        reason_detail = (
            f"Walaupun kedua cabang bertemu di titik ({a_tex}, {sp.latex(f_a)}), kemiringannya berubah secara tiba-tiba "
            f"dari {sp.latex(left_branch_slope)} menjadi {sp.latex(right_branch_slope)}, membentuk sudut tajam (corner)."
        )

    return PiecewiseResult(
        left_raw=left_raw,
        right_raw=right_raw,
        a_raw=a_raw,
        left_expr=left_expr,
        right_expr=right_expr,
        a_val=a_val,
        f_a=f_a,
        limit_left=limit_left,
        limit_right=limit_right,
        is_continuous=is_continuous,
        left_deriv_expr=left_deriv_expr,
        right_deriv_expr=right_deriv_expr,
        left_branch_slope=left_branch_slope,
        right_branch_slope=right_branch_slope,
        formal_left_deriv=formal_left_deriv,
        formal_right_deriv=formal_right_deriv,
        is_differentiable=is_differentiable,
        status_title=status_title,
        reason_summary=reason_summary,
        reason_detail=reason_detail,
        steps=steps,
    )
