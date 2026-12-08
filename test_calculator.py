"""Pengujian unit untuk calculator.py mencakup seluruh kasus wajib dan kasus batas."""

import io

import pytest
import sympy as sp
from PIL import Image, ImageDraw, ImageFont

from calculator import (
    ValidationError,
    X,
    analyze_piecewise,
    solve_first_derivative,
)
from ocr_helper import (
    _parse_offline_lines,
    _resolve_gemini_api_key,
    extract_math_from_image,
    normalize_ocr_math,
)


class TestMandatoryCases:
    """Lima kasus uji wajib sesuai spesifikasi."""

    def test_case_1_power_rule_polynomial(self):
        # 1. f(x) = 4x^2 + 3x - 2 -> f'(x) = 8x + 3 (Aturan pangkat)
        res = solve_first_derivative("4x^2 + 3x - 2")
        assert res.rule_type == "polynomial"
        assert sp.simplify(res.derivative_expr - (8 * X + 3)) == 0
        assert res.undefined_points == []
        assert len(res.steps_latex) >= 3

    def test_case_2_product_rule(self):
        # 2. f(x) = (2x + 1)(x - 3) -> f'(x) = 4x - 5 (Aturan hasil kali)
        res = solve_first_derivative("(2x + 1)(x - 3)")
        assert res.rule_type == "product"
        assert sp.simplify(res.u_expr - (2 * X + 1)) == 0
        assert sp.simplify(res.v_expr - (X - 3)) == 0
        assert sp.simplify(res.u_prime - 2) == 0
        assert sp.simplify(res.v_prime - 1) == 0
        assert sp.simplify(res.derivative_expr - (4 * X - 5)) == 0
        assert res.undefined_points == []

    def test_case_3_quotient_rule_with_undefined_point(self):
        # 3. f(x) = (x + 1)/(x - 2) -> f'(x) = -3/(x - 2)^2, tidak terdefinisi pada x = 2
        res = solve_first_derivative("(x + 1)/(x - 2)")
        assert res.rule_type == "quotient"
        assert sp.simplify(res.u_expr - (X + 1)) == 0
        assert sp.simplify(res.v_expr - (X - 2)) == 0
        assert sp.simplify(res.derivative_expr - (-3 / (X - 2) ** 2)) == 0
        assert res.undefined_points == [sp.Integer(2)]
        assert "2" in res.domain_explanation

    def test_case_4_piecewise_differentiable(self):
        # 4. f(x) = {x^2 untuk x < 1; 2x - 1 untuk x >= 1} di x = 1 -> diferensiabel
        res = analyze_piecewise("x^2", "2x - 1", "1")
        assert res.f_a == 1
        assert res.limit_left == 1
        assert res.limit_right == 1
        assert res.is_continuous is True
        assert res.left_branch_slope == 2
        assert res.right_branch_slope == 2
        assert res.is_differentiable is True
        assert "Diferensiabel" in res.status_title

    def test_case_5_piecewise_continuous_corner_not_differentiable(self):
        # 5. g(x) = {x^2 untuk x < 1; 3x - 2 untuk x >= 1} di x = 1 -> tidak diferensiabel
        res = analyze_piecewise("x^2", "3x - 2", "1")
        assert res.f_a == 1
        assert res.limit_left == 1
        assert res.limit_right == 1
        assert res.is_continuous is True
        assert res.left_branch_slope == 2
        assert res.right_branch_slope == 3
        assert res.is_differentiable is False
        assert "Tidak diferensiabel" in res.status_title
        assert "turunan kiri" in res.reason_summary.lower()


class TestAdditionalCasesAndValidation:
    """Kasus tambahan dan validasi keamanan input."""

    def test_single_polynomial_with_prefix_and_constant(self):
        res = solve_first_derivative("f(x) = -2x^2 + 5")
        assert res.rule_type == "polynomial"
        assert sp.simplify(res.derivative_expr - (-4 * X)) == 0

    def test_product_rule_quadratic_times_linear(self):
        res = solve_first_derivative("(x^2 + 1)(2x - 5)")
        assert res.rule_type == "product"
        assert sp.simplify(res.derivative_expr - (6 * X**2 - 10 * X + 2)) == 0

    def test_quotient_rule_quadratic_denominator_two_roots(self):
        res = solve_first_derivative("(x^2 + 1)/(x^2 - 4)")
        assert res.rule_type == "quotient"
        assert res.undefined_points == [sp.Integer(-2), sp.Integer(2)]
        assert sp.simplify(res.derivative_expr - (-10 * X / (X**2 - 4) ** 2)) == 0

    def test_quotient_rule_quadratic_denominator_no_real_roots(self):
        res = solve_first_derivative("(2x + 3)/(x^2 + 1)")
        assert res.rule_type == "quotient"
        assert res.undefined_points == []
        assert "diskriminan" in res.domain_explanation.lower()

    def test_quotient_rule_reducible_keeps_domain_hole(self):
        res = solve_first_derivative("(x^2 - 4)/(x - 2)")
        assert res.rule_type == "quotient"
        assert res.undefined_points == [sp.Integer(2)]
        assert sp.simplify(res.derivative_expr - 1) == 0

    def test_piecewise_jump_discontinuity_even_with_equal_slopes(self):
        res = analyze_piecewise("x", "x + 1", "0")
        assert res.is_continuous is False
        assert res.left_branch_slope == 1
        assert res.right_branch_slope == 1
        assert res.is_differentiable is False
        assert res.formal_left_deriv == sp.oo

    def test_piecewise_fractional_join_point(self):
        res = analyze_piecewise("x^2", "x - 1/4", "1/2")
        assert res.a_val == sp.Rational(1, 2)
        assert res.f_a == sp.Rational(1, 4)
        assert res.is_continuous is True
        assert res.is_differentiable is True

    @pytest.mark.parametrize(
        "bad_input",
        [
            "",
            "x^3 + 2x",
            "(x^3 + 1)(x - 2)",
            "(x + 1)/(x^3 - 1)",
            "(x + 1)(x + 2)(x + 3)",
            "(x + 1)/(x - 2) + 3",
            "(x + 1)/0",
            "1/0",
            "sin(x)",
            "log(x)",
            "x^(-1)",
            "2^x",
            "y^2 + 1",
            "__import__('os')",
        ],
    )
    def test_invalid_menu_a_inputs_rejected(self, bad_input):
        with pytest.raises(ValidationError):
            solve_first_derivative(bad_input)

    @pytest.mark.parametrize(
        "left,right,a",
        [
            ("x^3", "x", "1"),
            ("x", "x^3", "1"),
            ("sin(x)", "x", "0"),
            ("1/(x-1)", "x", "0"),
            ("x^2", "2x - 1", "x"),
            ("x^2", "2x - 1", ""),
        ],
    )
    def test_invalid_piecewise_inputs_rejected(self, left, right, a):
        with pytest.raises(ValidationError):
            analyze_piecewise(left, right, a)


class TestPhotoOCR:
    """Pengujian helper OCR untuk fitur Foto Soal."""

    def test_normalize_ocr_math(self):
        assert normalize_ocr_math("f(x) = 4 x ^ 2 + 3 x − 2") == "4x^2 + 3x - 2"
        assert normalize_ocr_math("y = (2x + 1)(x − 3)") == "(2x + 1)(x - 3)"

    def test_parse_offline_piecewise_lines(self):
        menu, fx, left_e, right_e, a_v = _parse_offline_lines(
            ["x^2, x < 1", "2x - 1, x >= 1"]
        )
        assert menu == "B"
        assert fx == ""
        assert left_e == "x^2"
        assert right_e == "2x - 1"
        assert a_v == "1"

    def test_extract_math_from_synthetic_image_offline(self, monkeypatch):
        import streamlit as st

        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setattr(st, "secrets", {})

        img = Image.new("RGB", (480, 120), color="white")
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=36)
        draw.text((24, 36), "4x^2 + 3x - 2", fill="black", font=font)
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        res = extract_math_from_image(buf.getvalue(), mime_type="image/png")
        assert res.detected_menu == "A"
        assert res.engine_label == "RapidOCR (Offline)"
        assert "4x" in res.fx_expr

    def test_gemini_uses_3_5_flash_lite_model(self, monkeypatch):
        from types import SimpleNamespace
        import google.genai as genai

        captured = {}

        class DummyModels:
            def generate_content(self, model, contents):
                captured["model"] = model
                return SimpleNamespace(
                    text='{"menu": "A", "fx": "4x^2 + 3x - 2", "left": "", "right": "", "a": "", "raw_text": "4x^2 + 3x - 2"}'
                )

        class DummyClient:
            def __init__(self, api_key):
                captured["api_key"] = api_key
                self.models = DummyModels()

        monkeypatch.setattr(genai, "Client", DummyClient)
        res = extract_math_from_image(
            b"fake-bytes", mime_type="image/png", gemini_api_key="dummy-key"
        )
        assert captured["model"] == "gemini-3.5-flash-lite"
        assert res.fx_expr == "4x^2 + 3x - 2"
        assert res.engine_label == "Gemini Vision API"

    def test_resolve_gemini_api_key_from_secrets_and_env(self, monkeypatch):
        import streamlit as st

        monkeypatch.setenv("GEMINI_API_KEY", "env-key")
        monkeypatch.setattr(st, "secrets", {"GEMINI_API_KEY": "secret-key"})
        assert _resolve_gemini_api_key() == "secret-key"
        assert _resolve_gemini_api_key("explicit-key") == "explicit-key"

        monkeypatch.setattr(st, "secrets", {})
        assert _resolve_gemini_api_key() == "env-key"
