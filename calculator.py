"""Modul logika simbolik murni untuk kalkulator turunan dan diferensiabilitas."""

from __future__ import annotations

import io
import re
import tokenize
from dataclasses import dataclass, field
from typing import Literal

import sympy as sp
from sympy.calculus.util import continuous_domain
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

X = sp.Symbol("x", real=True)

_TRANSFORMS = standard_transformations + (
    # Izinkan perkalian tersirat (misalnya 2x) dan tanda ^ untuk pangkat.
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
    "sqrt": sp.sqrt,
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
    """Error yang dilempar saat input melanggar aturan sintaks atau domain matematika."""


@dataclass
class DerivativeResult:
    """Hasil perhitungan terstruktur untuk Menu A (Turunan Pertama)."""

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
    """Hasil analisis terstruktur untuk Menu B (Diferensiabilitas Fungsi Potongan)."""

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
    """Membersihkan teks input dan menormalisasi simbol matematika (pangkat, koma, akar)."""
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
    # Samakan beberapa cara menulis akar agar tahap validasi cukup menangani format sqrt(...).
    text = re.sub(r"\bakar\s*\(", " sqrt(", text, flags=re.IGNORECASE)
    text = re.sub(r"√\s*\(", " sqrt(", text)
    text = re.sub(r"√\s*(\d+(?:\.\d+)?)", r" sqrt(\1) ", text)
    text = re.sub(r"√\s*([a-zA-Z]+)", r" sqrt(\1) ", text)
    if "√" in text:
        raise ValidationError(
            "Penulisan simbol akar '√' tidak valid. Gunakan √(ekspresi) atau sqrt(ekspresi)."
        )
    return text.strip()


def _validate_tokens(text: str, allow_x: bool = True) -> str:
    """Memvalidasi token input secara ketat sebelum diparsing oleh SymPy."""
    allowed_ops = {"+", "-", "*", "/", "^", "**", "(", ")"}
    tokens: list[tuple[int, str]] = []

    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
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
                low = tok.string.lower()
                if low == "x":
                    if not allow_x:
                        raise ValidationError(
                            "Nilai titik sambung a harus berupa konstanta real, bukan ekspresi dengan variabel x."
                        )
                    tokens.append((tokenize.NAME, "x"))
                elif low == "sqrt":
                    tokens.append((tokenize.NAME, "sqrt"))
                else:
                    raise ValidationError(
                        f"Simbol atau fungsi '{tok.string}' tidak didukung. "
                        "Gunakan hanya ekspresi aljabar (polinomial dan akar) dengan variabel x."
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

    # Bangun ulang ekspresi dari token yang sudah diizinkan, bukan dari teks mentah.
    normalized_parts: list[str] = []
    for idx, (ttype, tval) in enumerate(tokens):
        if ttype == tokenize.NAME and tval == "sqrt":
            has_lparen = (
                idx + 1 < len(tokens)
                and tokens[idx + 1] == (tokenize.OP, "(")
            )
            if not has_lparen:
                raise ValidationError(
                    "Penulisan 'sqrt' harus diikuti tanda kurung, contoh: sqrt(x) atau √(x + 1)."
                )

        if idx > 0:
            ptype, pval = tokens[idx - 1]
            if ptype == tokenize.NAME and pval == "x" and ttype == tokenize.NUMBER:
                raise ValidationError(
                    f"Penulisan 'x {tval}' tidak jelas. Gunakan 'x^{tval}' untuk pangkat atau '{tval}x' untuk koefisien."
                )
            prev_is_val = (
                ptype == tokenize.NUMBER
                or (ptype == tokenize.NAME and pval == "x")
                or (ptype == tokenize.OP and pval == ")")
            )
            curr_is_val = (
                ttype in (tokenize.NUMBER, tokenize.NAME)
                or (ttype == tokenize.OP and tval == "(")
            )
            # Tambahkan '*' untuk perkalian tersirat, kecuali sebelum kurung sqrt.
            if prev_is_val and curr_is_val:
                normalized_parts.append("*")
        normalized_parts.append(tval)

    return "".join(normalized_parts)


def _safe_parse_expr(raw_text: str, allow_x: bool = True) -> sp.Expr:
    """Memparsing teks aljabar secara aman melalui parse_expr tanpa evaluasi langsung."""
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
            "Fungsi non-aljabar (seperti sin, cos, log, exp) tidak didukung."
        )

    float_atoms = list(expr.atoms(sp.Float))
    if float_atoms:
        # Ubah desimal menjadi pecahan eksak agar hasil simbolik tidak membawa galat pembulatan.
        expr = expr.xreplace({f: sp.Rational(str(f)) for f in float_atoms})

    _validate_algebraic_powers(expr, has_slash="/" in validated_text)
    return expr


def _validate_algebraic_powers(expr: sp.Expr, has_slash: bool) -> None:
    """Memvalidasi pangkat: izinkan bilangan bulat 0..2 serta akar/pangkat pecahan positif <= 2."""
    for node in sp.preorder_traversal(expr):
        if not isinstance(node, sp.Pow):
            continue
        base, exp = node.args
        if exp.has(X):
            raise ValidationError(
                "Pangkat dengan variabel x (fungsi eksponensial) tidak didukung."
            )
        try:
            exp_val = sp.simplify(exp)
        except Exception as exc:
            raise ValidationError("Eksponen tidak valid.") from exc

        if not exp_val.is_Rational:
            raise ValidationError(
                "Pangkat harus berupa bilangan bulat non-negatif (0, 1, 2) atau pangkat akar rasional (misal 1/2)."
            )

        # Pembagian ditulis sebagai pangkat -1 oleh SymPy; izinkan hanya bentuk hasil bagi.
        if exp_val < 0:
            if exp_val == -1 and has_slash:
                continue
            raise ValidationError(
                "Pangkat negatif tidak didukung langsung. Gunakan bentuk hasil bagi u(x)/v(x) jika ingin pembagian."
            )

        if base.has(X) and exp_val > 2:
            raise ValidationError(
                f"Pangkat x^({exp_val}) melebihi batas maksimal derajat 2."
            )


def _check_polynomial(expr: sp.Expr, max_degree: int = 2) -> tuple[bool, int]:
    """Mengembalikan (apakah_polinomial_valid, derajat)."""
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


def _has_variable_root(expr: sp.Expr) -> bool:
    """Memeriksa apakah ekspresi mengandung akar/pangkat pecahan pada variabel x."""
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow):
            base, exp = node.args
            exp_val = sp.simplify(exp)
            if base.has(X) and exp_val.is_Rational and not exp_val.is_Integer:
                return True
    return False


def _validate_algebraic_component(
    expr: sp.Expr,
    non_alg_msg: str,
    max_degree: int = 2,
) -> tuple[sp.Expr, bool, int]:
    """
    Memvalidasi komponen aljabar: boleh polinomial derajat <= max_degree
    atau kombinasi polinomial/akar (dengan radikan polinomial derajat <= max_degree).
    Mengembalikan (ekspresi, apakah_mengandung_akar_x, derajat_atau_-1).
    """
    is_poly, deg = _check_polynomial(expr, max_degree=max_degree)
    if is_poly:
        return sp.expand(expr), False, deg

    if deg > max_degree:
        raise ValidationError(
            f"Polinomial berderajat {deg}, melebihi batas maksimal derajat {max_degree}."
        )

    if not _has_variable_root(expr):
        raise ValidationError(non_alg_msg)

    # Penyebut yang memuat x harus diproses sebagai bentuk hasil bagi, bukan komponen biasa.
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow):
            base, exp = node.args
            exp_val = sp.simplify(exp)
            if base.has(X) and exp_val < 0:
                raise ValidationError(non_alg_msg)
            if base.has(X) and exp_val.is_Rational and not exp_val.is_Integer:
                if _has_variable_root(base):
                    raise ValidationError(
                        "Bentuk akar bertingkat pada variabel x tidak didukung."
                    )
                inner_ok, inner_deg = _check_polynomial(base, max_degree=max_degree)
                if not inner_ok:
                    if inner_deg > max_degree:
                        raise ValidationError(
                            f"Polinomial di dalam akar berderajat {inner_deg}, melebihi batas maksimal derajat {max_degree}."
                        )
                    raise ValidationError(non_alg_msg)
    return expr, True, -1


def _wrap_paren_latex(expr: sp.Expr) -> str:
    """Membungkus ekspresi dengan tanda kurung LaTeX bila memuat penjumlahan atau tanda minus."""
    tex = sp.latex(expr)
    expanded = sp.expand(expr)
    if isinstance(expanded, sp.Add) or expanded.could_extract_minus_sign():
        return rf"\left({tex}\right)"
    return tex


def _is_negative_coeff(coeff: sp.Expr) -> bool:
    """Menentukan apakah konstanta real bernilai negatif secara aman."""
    if coeff.is_extended_negative:
        return True
    try:
        val = coeff.evalf()
        return bool(val.is_real and float(val) < 0)
    except Exception:
        return False


def _format_power_rule_steps(
    expr: sp.Expr, label: str = "f"
) -> tuple[sp.Expr, list[tuple[str, str]]]:
    """Menyusun langkah-langkah aturan pangkat dalam notasi LaTeX untuk polinomial derajat <= 2."""
    expanded = sp.expand(expr)
    deriv = sp.diff(expanded, X)

    # Ambil koefisien tiap pangkat agar langkah aturan pangkat dapat ditampilkan per suku.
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
        neg = _is_negative_coeff(coeff)
        if is_first:
            return f"-{inner_tex}" if neg else inner_tex
        return f"- {inner_tex}" if neg else f"+ {inner_tex}"

    if a != 0:
        abs_a = sp.simplify(sp.Abs(a))
        term_tex = r"x^2" if abs_a == 1 else rf"{_wrap_paren_latex(abs_a)}x^2"
        term_deriv_parts.append(
            _signed_term(a, rf"\frac{{d}}{{dx}}\left[{term_tex}\right]", is_first=True)
        )
        applied = r"2x^{2-1}" if abs_a == 1 else rf"{_wrap_paren_latex(abs_a)} \cdot 2x^{{2-1}}"
        power_applied_parts.append(_signed_term(a, applied, is_first=True))

    if b != 0:
        is_first = len(term_deriv_parts) == 0
        abs_b = sp.simplify(sp.Abs(b))
        term_tex = "x" if abs_b == 1 else rf"{_wrap_paren_latex(abs_b)}x"
        term_deriv_parts.append(
            _signed_term(b, rf"\frac{{d}}{{dx}}\left[{term_tex}\right]", is_first=is_first)
        )
        applied = r"1 \cdot x^{1-1}" if abs_b == 1 else rf"{_wrap_paren_latex(abs_b)} \cdot 1x^{{1-1}}"
        power_applied_parts.append(_signed_term(b, applied, is_first=is_first))

    if c != 0 or not term_deriv_parts:
        is_first = not term_deriv_parts
        sign_ref = c if c != 0 else sp.Integer(1)
        abs_c = sp.simplify(sp.Abs(c))
        term_deriv_parts.append(
            _signed_term(sign_ref, rf"\frac{{d}}{{dx}}\left[{sp.latex(abs_c)}\right]", is_first=is_first)
        )
        power_applied_parts.append(_signed_term(sign_ref, "0", is_first=is_first))

    steps.append(
        ("Diferensiasi per suku", rf"{label}'(x) = {' '.join(term_deriv_parts)}")
    )
    steps.append(
        ("Terapkan aturan pangkat", rf"{label}'(x) = {' '.join(power_applied_parts)}")
    )
    steps.append(("Hasil akhir sederhana", rf"{label}'(x) = {sp.latex(deriv)}"))
    return deriv, steps


def _format_root_power_steps(expr: sp.Expr) -> tuple[sp.Expr, list[tuple[str, str]]]:
    """Menyusun langkah turunan ekspresi aljabar yang memuat bentuk akar."""
    terms = sp.Add.make_args(expr)
    power_terms_tex: list[str] = []
    deriv_parts_tex: list[str] = []

    def _to_frac_power_tex(node: sp.Expr) -> str:
        replaced = node.replace(
            lambda t: isinstance(t, sp.Pow) and sp.simplify(t.exp).is_Rational and not sp.simplify(t.exp).is_Integer,
            lambda t: sp.Pow(t.base, sp.simplify(t.exp), evaluate=False),
        )
        return sp.latex(replaced)

    for idx, term in enumerate(terms):
        t_clean = sp.simplify(term)
        t_deriv = sp.simplify(sp.diff(t_clean, X))
        power_tex = _to_frac_power_tex(t_clean)
        if idx == 0:
            power_terms_tex.append(power_tex)
            deriv_parts_tex.append(rf"\frac{{d}}{{dx}}\left[{sp.latex(t_clean)}\right]")
        else:
            power_terms_tex.append(f"+ {power_tex}" if not power_tex.startswith("-") else power_tex)
            deriv_parts_tex.append(rf"+ \frac{{d}}{{dx}}\left[{sp.latex(t_clean)}\right]")

    deriv_final = sp.simplify(sp.diff(expr, X))
    steps: list[tuple[str, str]] = [
        (
            "Ubah akar ke bentuk pangkat pecahan",
            rf"f(x) = {' '.join(power_terms_tex)}",
        ),
        (
            "Diferensiasi per suku dengan aturan pangkat dan rantai",
            rf"f'(x) = {' '.join(deriv_parts_tex)}",
        ),
        (
            "Hasil akhir sederhana",
            rf"f'(x) = {sp.latex(deriv_final)}",
        ),
    ]
    return deriv_final, steps


def _collect_mul_factors(expr: sp.Expr) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """Memisahkan faktor Mul/Pow menjadi daftar faktor pembilang dan penyebut."""
    args = expr.args if isinstance(expr, sp.Mul) else (expr,)
    num_factors: list[sp.Expr] = []
    den_factors: list[sp.Expr] = []

    for arg in args:
        # Pangkat bulat negatif menunjukkan faktor yang perlu dipindahkan ke penyebut.
        if isinstance(arg, sp.Pow) and sp.simplify(arg.exp).is_Integer and int(sp.simplify(arg.exp)) < 0:
            power = -int(sp.simplify(arg.exp))
            den_factors.append(arg.base if power == 1 else arg.base**power)
        elif isinstance(arg, sp.Mul):
            sub_num, sub_den = _collect_mul_factors(arg)
            num_factors.extend(sub_num)
            den_factors.extend(sub_den)
        else:
            num_factors.append(arg)

    return num_factors, den_factors


def _solve_general_domain(expr_fx: sp.Expr, expr_dfx: sp.Expr) -> tuple[str, str]:
    """Menentukan domain real untuk f(x) dan f'(x) bila terdapat bentuk akar atau pembagi."""
    try:
        # Domain turunan dipakai karena domainnya dapat lebih sempit daripada domain fungsi.
        dom_f = continuous_domain(expr_fx, X, sp.S.Reals)
        dom_df = continuous_domain(expr_dfx, X, sp.S.Reals)
    except Exception:
        return r"x \in \mathbb{R}", "Periksa syarat nilai dalam akar ≥ 0 dan penyebut ≠ 0."

    if dom_df == sp.S.Reals:
        return r"x \in \mathbb{R}", "Fungsi dan turunannya terdefinisi untuk seluruh bilangan real."

    note_tex = rf"x \in {sp.latex(dom_df)}"
    explanation = (
        f"Domain f(x): x ∈ {sp.latex(dom_f)}. "
        f"Domain turunan f'(x): x ∈ {sp.latex(dom_df)} (syarat nilai dalam akar tidak negatif dan penyebut ≠ 0)."
    )
    return note_tex, explanation


def _solve_polynomial_or_root_form(raw_expr: str, expr: sp.Expr) -> DerivativeResult:
    """Menyelesaikan bentuk 1: polinomial tunggal atau ekspresi akar tunggal."""
    cleaned_expr, has_root, _ = _validate_algebraic_component(
        expr,
        non_alg_msg=(
            "Bentuk fungsi tidak dikenali. Gunakan polinomial tunggal, bentuk akar, "
            "hasil kali dua komponen, atau hasil bagi dua komponen (derajat maks. 2)."
        ),
    )

    if not has_root:
        deriv, steps = _format_power_rule_steps(cleaned_expr)
        return DerivativeResult(
            raw_input=raw_expr,
            rule_type="polynomial",
            rule_label="Aturan Pangkat (Polinomial Tunggal)",
            formula_latex=r"\frac{d}{dx}(x^n) = n x^{n-1}",
            fx_expr=cleaned_expr,
            fx_latex=sp.latex(cleaned_expr),
            derivative_expr=deriv,
            derivative_latex=sp.latex(deriv),
            steps_latex=steps,
        )

    deriv, steps = _format_root_power_steps(cleaned_expr)
    domain_note, domain_explain = _solve_general_domain(cleaned_expr, deriv)
    return DerivativeResult(
        raw_input=raw_expr,
        rule_type="polynomial",
        rule_label="Aturan Pangkat dan Rantai (Bentuk Akar)",
        formula_latex=r"\frac{d}{dx}\left(u^n\right) = n u^{n-1} \cdot u'",
        fx_expr=cleaned_expr,
        fx_latex=sp.latex(cleaned_expr),
        derivative_expr=deriv,
        derivative_latex=sp.latex(deriv),
        steps_latex=steps,
        domain_note_latex=domain_note,
        domain_explanation=domain_explain,
    )


def _solve_product_form(
    raw_expr: str, num_factors: list[sp.Expr]
) -> DerivativeResult | None:
    """Menyelesaikan bentuk 2: hasil kali dua polinomial/akar, atau None jika hanya satu komponen."""
    const_prod = sp.Integer(1)
    var_factors: list[sp.Expr] = []
    any_root = False

    # Gabungkan konstanta ke faktor pertama; aturan hasil kali hanya perlu dua faktor variabel.
    for factor in num_factors:
        validated_f, has_root, deg = _validate_algebraic_component(
            factor,
            non_alg_msg="Setiap faktor pada bentuk hasil kali harus berupa polinomial atau akar berderajat maksimal 2.",
        )
        if not validated_f.has(X) and deg == 0:
            const_prod *= validated_f
        else:
            var_factors.append(validated_f)
            any_root = any_root or has_root

    if len(var_factors) > 2:
        raise ValidationError(
            "Ekspresi memiliki lebih dari dua faktor bervariabel x. "
            "Masukkan tepat hasil kali dua komponen, contoh: (2x + 1)(x - 3) atau x*sqrt(x + 1)."
        )
    if len(var_factors) < 2:
        return None

    u_expr = sp.simplify(const_prod * var_factors[0]) if const_prod != 1 else var_factors[0]
    v_expr = var_factors[1]
    u_prime = sp.simplify(sp.diff(u_expr, X))
    v_prime = sp.simplify(sp.diff(v_expr, X))

    substituted_tex = (
        rf"{_wrap_paren_latex(u_prime)}{_wrap_paren_latex(v_expr)}"
        rf" + {_wrap_paren_latex(u_expr)}{_wrap_paren_latex(v_prime)}"
    )
    part1_exp = sp.simplify(u_prime * v_expr) if any_root else sp.expand(u_prime * v_expr)
    part2_exp = sp.simplify(u_expr * v_prime) if any_root else sp.expand(u_expr * v_prime)
    deriv_final = sp.simplify(part1_exp + part2_exp) if any_root else sp.expand(part1_exp + part2_exp)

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

    fx_combined = sp.Mul(u_expr, v_expr, evaluate=False)
    if any_root:
        domain_note, domain_explain = _solve_general_domain(u_expr * v_expr, deriv_final)
    else:
        domain_note, domain_explain = (
            r"x \in \mathbb{R}",
            "Fungsi dan turunannya terdefinisi untuk seluruh bilangan real.",
        )

    return DerivativeResult(
        raw_input=raw_expr,
        rule_type="product",
        rule_label="Aturan Hasil Kali",
        formula_latex=r"(uv)' = u'v + uv'",
        fx_expr=fx_combined,
        fx_latex=rf"{_wrap_paren_latex(u_expr)}{_wrap_paren_latex(v_expr)}",
        derivative_expr=deriv_final,
        derivative_latex=sp.latex(deriv_final),
        steps_latex=steps,
        domain_note_latex=domain_note,
        domain_explanation=domain_explain,
        u_expr=u_expr,
        v_expr=v_expr,
        u_prime=u_prime,
        v_prime=v_prime,
    )


def _describe_quotient_domain(
    u_expr: sp.Expr,
    v_expr: sp.Expr,
    v_deg: int,
    deriv_expr: sp.Expr,
    has_root: bool,
) -> tuple[list[sp.Expr], str, str]:
    """Menentukan titik pembuat nol penyebut serta penjelasan domain realnya."""
    roots_set = sp.solveset(v_expr, X, sp.S.Reals)
    undefined_points = (
        sorted(list(roots_set), key=lambda r: float(r.evalf()))
        if isinstance(roots_set, sp.FiniteSet)
        else []
    )

    if has_root:
        note_tex, explanation = _solve_general_domain(u_expr / v_expr, deriv_expr)
        return undefined_points, note_tex, explanation

    if undefined_points:
        neq_list = ", ".join(rf"x \neq {sp.latex(pt)}" for pt in undefined_points)
        roots_str = ", ".join(sp.latex(pt) for pt in undefined_points)
        explanation = (
            f"Penyebut v(x) = 0 pada x = {roots_str}, sehingga f(x) "
            f"dan f'(x) tidak terdefinisi di titik tersebut ({neq_list})."
        )
        return undefined_points, neq_list, explanation

    if v_deg == 2:
        v_poly = sp.Poly(v_expr, X)
        disc = sp.simplify(v_poly.nth(1) ** 2 - 4 * v_poly.nth(2) * v_poly.nth(0))
        explanation = (
            f"Penyebut merupakan kuadrat dengan diskriminan D = {sp.latex(disc)} < 0, "
            "sehingga tidak memiliki akar real (v(x) ≠ 0 untuk semua x ∈ ℝ)."
        )
    else:
        explanation = (
            "Penyebut bernilai konstan tak nol sehingga terdefinisi untuk semua x ∈ ℝ."
        )
    return [], r"x \in \mathbb{R}", explanation


def _solve_quotient_form(
    raw_expr: str, num_factors: list[sp.Expr], den_factors: list[sp.Expr]
) -> DerivativeResult:
    """Menyelesaikan bentuk 3: hasil bagi dua polinomial/akar dengan aturan hasil bagi."""
    if len(den_factors) > 1:
        raise ValidationError(
            "Bentuk hasil bagi hanya mendukung satu penyebut, contoh: (x + 1)/(x - 2) atau (x + 1)/sqrt(x - 2)."
        )

    # Pisahkan konstanta dari faktor variabel sebelum membentuk u(x) / v(x).
    num_consts = [f for f in num_factors if not f.has(X)]
    num_vars = [f for f in num_factors if f.has(X)]
    if len(num_vars) > 1:
        raise ValidationError(
            "Ekspresi mencampurkan hasil kali dan hasil bagi. Gunakan tepat satu pembilang dan satu penyebut, contoh: (x + 1)/(x - 2)."
        )

    const_num = sp.Integer(1)
    for c in num_consts:
        const_num *= c
    u_raw = const_num * (num_vars[0] if num_vars else sp.Integer(1))
    v_raw = den_factors[0]

    msg_quotient = "Pada bentuk hasil bagi, pembilang dan penyebut harus berupa polinomial atau akar berderajat maksimal 2."
    u_expr, u_has_root, _ = _validate_algebraic_component(u_raw, non_alg_msg=msg_quotient)
    v_expr, v_has_root, v_deg = _validate_algebraic_component(v_raw, non_alg_msg=msg_quotient)
    any_root = u_has_root or v_has_root

    if sp.simplify(v_expr) == 0:
        raise ValidationError("Penyebut tidak boleh bernilai nol.")

    # Pecahan konstanta murni (misal 1/2 atau 1/sqrt(2)) ditangani sebagai konstanta
    if not u_expr.has(X) and not v_expr.has(X):
        return _solve_polynomial_or_root_form(raw_expr, sp.simplify(u_expr / v_expr))

    u_prime = sp.simplify(sp.diff(u_expr, X))
    v_prime = sp.simplify(sp.diff(v_expr, X))
    raw_num = u_prime * v_expr - u_expr * v_prime
    expanded_num = sp.simplify(raw_num) if any_root else sp.expand(raw_num)
    v_sq_tex = rf"{_wrap_paren_latex(v_expr)}^2"
    v_sq_expr = sp.simplify(v_expr**2) if v_has_root else v_expr**2
    deriv_unsimplified = expanded_num / v_sq_expr
    deriv_simplified = sp.simplify(deriv_unsimplified) if any_root else sp.cancel(deriv_unsimplified)

    undefined_points, domain_note_latex, domain_explanation = _describe_quotient_domain(
        u_expr, v_expr, v_deg, deriv_simplified, any_root
    )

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
            "Sederhanakan pembilang",
            rf"f'(x) = \frac{{{sp.latex(expanded_num)}}}{{{v_sq_tex}}}",
        ),
    ]

    # Jangan hilangkan syarat penyebut asli saat menyederhanakan turunan.
    if any_root:
        if sp.latex(deriv_simplified) != sp.latex(deriv_unsimplified):
            steps.append(("Penyederhanaan akhir", rf"f'(x) = {sp.latex(deriv_simplified)}"))
        final_deriv_expr = deriv_simplified
        final_deriv_latex = sp.latex(deriv_simplified)
    else:
        _, den_c = sp.fraction(deriv_simplified)
        if sp.expand(den_c - sp.expand(v_expr**2)) != 0:
            suffix = rf", \quad \text{{untuk }} {domain_note_latex}" if undefined_points else ""
            label_simp = (
                "Penyederhanaan akhir (dengan syarat domain tetap)"
                if undefined_points
                else "Penyederhanaan akhir"
            )
            steps.append((label_simp, rf"f'(x) = {sp.latex(deriv_simplified)}{suffix}"))
            final_deriv_expr = deriv_simplified
            final_deriv_latex = sp.latex(deriv_simplified)
        else:
            final_deriv_expr = deriv_unsimplified
            final_deriv_latex = rf"\frac{{{sp.latex(expanded_num)}}}{{{v_sq_tex}}}"

    if any_root:
        steps.append(("Pemeriksaan domain turunan", domain_note_latex))
    elif undefined_points:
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
        fx_latex=rf"\frac{{{sp.latex(u_expr)}}}{{{sp.latex(v_expr)}}}",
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


def solve_first_derivative(raw_expr: str) -> DerivativeResult:
    """Memparsing, memvalidasi, mendeteksi aturan, dan menghitung turunan pertama untuk Menu A."""
    preprocessed = _preprocess_text(raw_expr, strip_fn_prefix=True)
    expr = _safe_parse_expr(preprocessed, allow_x=True)

    # Kenali hasil bagi lebih dulu, lalu hasil kali; sisanya ditangani sebagai satu ekspresi.
    if isinstance(expr, (sp.Mul, sp.Pow)):
        num_factors, den_factors = _collect_mul_factors(expr)
        if den_factors:
            return _solve_quotient_form(raw_expr, num_factors, den_factors)
        if isinstance(expr, sp.Mul):
            product_res = _solve_product_form(raw_expr, num_factors)
            if product_res is not None:
                return product_res

    return _solve_polynomial_or_root_form(raw_expr, expr)


def _parse_algebraic_branch(raw: str, branch_name: str) -> sp.Expr:
    """Memparsing dan memvalidasi satu cabang fungsi potongan sebagai polinomial atau akar."""
    preprocessed = _preprocess_text(raw, strip_fn_prefix=True)
    expr = _safe_parse_expr(preprocessed, allow_x=True)
    cleaned, _, _ = _validate_algebraic_component(
        expr,
        non_alg_msg=f"{branch_name} harus berupa polinomial (maks. derajat 2) atau bentuk akar aljabar.",
    )
    return cleaned


def _parse_real_constant(raw: str) -> sp.Expr:
    """Memparsing konstanta real (termasuk pecahan dan akar konstan) untuk titik sambung a."""
    preprocessed = _preprocess_text(raw, strip_fn_prefix=False)
    expr = _safe_parse_expr(preprocessed, allow_x=False)
    try:
        val = sp.simplify(expr)
    except ZeroDivisionError as exc:
        raise ValidationError(
            "Pembagian dengan nol pada titik sambung a tidak diperbolehkan."
        ) from exc
    if val.has(sp.zoo, sp.oo, -sp.oo, sp.nan) or val.has(X) or not val.is_real:
        raise ValidationError(
            "Nilai titik sambung a harus berupa bilangan real (misal 1, -2, 1/2, atau sqrt(2))."
        )
    return val


def _format_limit_val(val: sp.Expr) -> str:
    """Memformat hasil limit SymPy (termasuk tak hingga) ke notasi LaTeX."""
    if val is sp.oo:
        return r"+\infty"
    if val is -sp.oo:
        return r"-\infty"
    if val is sp.zoo:
        return r"\text{tidak ada (tak terdefinisi)}"
    return sp.latex(val)


def _ensure_real_near_point(
    expr: sp.Expr, a_val: sp.Expr, side: Literal["left", "right"], branch_name: str
) -> None:
    """Memastikan cabang fungsi bernilai real di dekat titik sambung x = a."""
    eps = sp.Rational(1, 1000)
    probe = a_val - eps if side == "left" else a_val + eps
    val = sp.simplify(expr.subs(X, probe))
    if val.has(sp.I) or not val.is_real:
        raise ValidationError(
            f"{branch_name} tidak bernilai real di sekitar x = {sp.latex(a_val)} (nilai di dalam akar negatif)."
        )


def analyze_piecewise(
    left_raw: str, right_raw: str, a_raw: str
) -> PiecewiseResult:
    """Menganalisis kontinuitas dan diferensiabilitas fungsi potongan dua cabang di x = a."""
    left_expr = _parse_algebraic_branch(left_raw, "Cabang kiri (x < a)")
    right_expr = _parse_algebraic_branch(right_raw, "Cabang kanan (x ≥ a)")
    a_val = _parse_real_constant(a_raw)
    a_tex = sp.latex(a_val)

    _ensure_real_near_point(left_expr, a_val, "left", "Cabang kiri (x < a)")
    _ensure_real_near_point(right_expr, a_val, "right", "Cabang kanan (x ≥ a)")

    # Titik a termasuk cabang kanan, sedangkan limit dihitung dari masing-masing sisi.
    f_a = sp.simplify(right_expr.subs(X, a_val))
    limit_left = sp.simplify(sp.limit(left_expr, X, a_val, dir="-"))
    limit_right = sp.simplify(sp.limit(right_expr, X, a_val, dir="+"))

    for v, label in ((f_a, "f(a)"), (limit_left, "limit kiri"), (limit_right, "limit kanan")):
        if v.has(sp.I) or not v.is_real:
            raise ValidationError(
                f"Nilai {label} di x = {a_tex} tidak terdefinisi pada bilangan real."
            )

    is_continuous = bool(
        sp.simplify(limit_left - limit_right) == 0
        and sp.simplify(limit_right - f_a) == 0
    )

    # Gunakan limit turunan agar bentuk akar tetap dapat dianalisis di titik batas seperti x = 0.
    left_deriv_expr = sp.simplify(sp.diff(left_expr, X))
    right_deriv_expr = sp.simplify(sp.diff(right_expr, X))
    left_branch_slope = sp.simplify(sp.limit(left_deriv_expr, X, a_val, dir="-"))
    right_branch_slope = sp.simplify(sp.limit(right_deriv_expr, X, a_val, dir="+"))

    h = sp.Symbol("h", real=True)
    formal_left_deriv = sp.limit((left_expr.subs(X, a_val + h) - f_a) / h, h, 0, dir="-")
    formal_right_deriv = sp.limit((right_expr.subs(X, a_val + h) - f_a) / h, h, 0, dir="+")

    slopes_finite_and_equal = (
        bool(left_branch_slope.is_real and left_branch_slope.is_finite)
        and bool(right_branch_slope.is_real and right_branch_slope.is_finite)
        and sp.simplify(left_branch_slope - right_branch_slope) == 0
    )
    # Diferensiabilitas mensyaratkan fungsi kontinu dan gradien kiri-kanan sama serta berhingga.
    is_differentiable = is_continuous and slopes_finite_and_equal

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
        f"Limit kiri, limit kanan, dan f({a_tex}) bernilai sama ({sp.latex(f_a)}), sehingga fungsi kontinu di x = {a_tex}."
        if is_continuous
        else f"Limit kiri ({sp.latex(limit_left)}) ≠ limit kanan ({sp.latex(limit_right)}), sehingga fungsi tidak kontinu di x = {a_tex}."
    )

    if is_continuous:
        deriv_tex = (
            rf"f'_{{1}}(x) = {sp.latex(left_deriv_expr)} \implies f'_-({a_tex}) = {_format_limit_val(left_branch_slope)}"
            + r" \\ "
            + rf"f'_{{2}}(x) = {sp.latex(right_deriv_expr)} \implies f'_+({a_tex}) = {_format_limit_val(right_branch_slope)}"
        )
        if is_differentiable:
            deriv_explain = (
                f"Fungsi kontinu di x = {a_tex}; turunan kiri dan turunan kanan bernilai sama ({sp.latex(left_branch_slope)})."
            )
        else:
            deriv_explain = (
                f"Turunan kiri f'_-({a_tex}) = {_format_limit_val(left_branch_slope)} berbeda dengan "
                f"turunan kanan f'_+({a_tex}) = {_format_limit_val(right_branch_slope)}."
            )
    else:
        deriv_tex = (
            rf"f'_-({a_tex}) = \lim_{{h \to 0^-}} \frac{{f({a_tex}+h) - f({a_tex})}}{{h}} = {_format_limit_val(formal_left_deriv)} \text{{ (tidak ada)}}"
            + r" \\ "
            + rf"f'_+({a_tex}) = \lim_{{h \to 0^+}} \frac{{f({a_tex}+h) - f({a_tex})}}{{h}} = {_format_limit_val(formal_right_deriv)}"
            + r" \\ "
            + rf"\text{{(Gradien cabang: }} f'_{{1}}({a_tex}) = {_format_limit_val(left_branch_slope)}, \; f'_{{2}}({a_tex}) = {_format_limit_val(right_branch_slope)}\text{{)}}"
        )
        deriv_explain = (
            f"Karena diskontinu di x = {a_tex}, limit definisi turunan kiri divergen "
            f"({_format_limit_val(formal_left_deriv)}) sehingga f'_-({a_tex}) tidak ada; "
            f"gradien masing-masing cabang adalah {_format_limit_val(left_branch_slope)} dan {_format_limit_val(right_branch_slope)}."
        )

    steps: list[tuple[str, str, str]] = [
        (
            f"1. Nilai Fungsi f({a_tex})",
            rf"f({a_tex}) = \left. \left({sp.latex(right_expr)}\right) \right|_{{x={a_tex}}} = {sp.latex(f_a)}",
            f"Titik x = {a_tex} berada pada cabang kanan (x ≥ {a_tex}).",
        ),
        (
            f"2. Limit Kiri, Limit Kanan, dan Kontinuitas di x = {a_tex}",
            limit_tex,
            cont_explain,
        ),
        (
            f"3. Turunan Kiri f'_-({a_tex}) dan Turunan Kanan f'_+({a_tex})",
            deriv_tex,
            deriv_explain,
        ),
    ]

    if is_differentiable:
        status_title = f"Diferensiabel di x = {a_tex}"
        reason_summary = (
            f"Fungsi kontinu di x = {a_tex} dan turunan kiri sama dengan turunan kanan "
            f"({sp.latex(left_branch_slope)})."
        )
        reason_detail = (
            f"Nilai turunan di titik sambung adalah f'({a_tex}) = {sp.latex(left_branch_slope)}."
        )
    elif not is_continuous:
        status_title = f"Tidak diferensiabel di x = {a_tex}"
        reason_summary = (
            f"Fungsi tidak kontinu di x = {a_tex} karena limit kiri ({sp.latex(limit_left)}) ≠ limit kanan ({sp.latex(limit_right)})."
        )
        if sp.simplify(left_branch_slope - right_branch_slope) == 0:
            reason_detail = (
                f"Kontinuitas adalah syarat perlu diferensiabilitas; meskipun gradien kedua cabang sama "
                f"({sp.latex(left_branch_slope)}), grafik terputus di x = {a_tex}."
            )
        else:
            reason_detail = (
                f"Kontinuitas adalah syarat perlu diferensiabilitas, sehingga fungsi tidak diferensiabel di x = {a_tex}."
            )
    elif not (left_branch_slope.is_finite and right_branch_slope.is_finite):
        status_title = f"Tidak diferensiabel di x = {a_tex}"
        reason_summary = (
            f"Fungsi kontinu di x = {a_tex}, tetapi turunan satu sisi bernilai tak hingga (garis singgung vertikal)."
        )
        reason_detail = (
            f"Turunan kiri ({_format_limit_val(left_branch_slope)}) atau turunan kanan ({_format_limit_val(right_branch_slope)}) tidak hingga."
        )
    else:
        status_title = f"Tidak diferensiabel di x = {a_tex}"
        reason_summary = (
            f"Fungsi kontinu di x = {a_tex}, tetapi turunan kiri ({sp.latex(left_branch_slope)}) ≠ "
            f"turunan kanan ({sp.latex(right_branch_slope)})."
        )
        reason_detail = (
            f"Kedua cabang bertemu di ({a_tex}, {sp.latex(f_a)}) dengan kemiringan berbeda, membentuk sudut tajam."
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
