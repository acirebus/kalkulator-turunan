"""Streamlit web application for Derivative & Piecewise Differentiability Calculator."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

from calculator import (
    DerivativeResult,
    PiecewiseResult,
    ValidationError,
    X,
    analyze_piecewise,
    solve_first_derivative,
)

st.set_page_config(
    page_title="Kalkulator Turunan & Diferensiabilitas",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
    }
    .step-card {
        background: rgba(248, 250, 252, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-left: 4px solid #2563eb;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .step-title {
        font-weight: 600;
        font-size: 0.95rem;
        color: #1e293b;
        margin-bottom: 0.35rem;
    }
    .rule-pill {
        display: inline-block;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        background-color: #dbeafe;
        color: #1d4ed8;
        margin-bottom: 0.5rem;
    }
    @media (prefers-color-scheme: dark) {
        .step-card {
            background: rgba(30, 41, 59, 0.55);
            border-color: rgba(148, 163, 184, 0.25);
        }
        .step-title {
            color: #e2e8f0;
        }
        .rule-pill {
            background-color: rgba(37, 99, 235, 0.25);
            color: #93c5fd;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _eval_expr_array(expr: sp.Expr, xs: np.ndarray, y_clip: float = 40.0) -> np.ndarray:
    """Safely evaluate a SymPy expression over a NumPy array, masking poles as NaN."""
    fn = sp.lambdify(X, expr, modules=["numpy"])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        raw = fn(xs)
        arr = np.broadcast_to(np.asarray(raw, dtype=float), xs.shape).copy()
    arr[~np.isfinite(arr)] = np.nan
    arr[np.abs(arr) > y_clip] = np.nan
    return arr


def _plot_menu_a(res: DerivativeResult) -> go.Figure:
    """Create an interactive Plotly chart of f(x) and f'(x) with asymptote markers."""
    poles = [float(p.evalf()) for p in res.undefined_points]
    if poles:
        center = float(np.mean(poles))
        span = max(6.0, (max(poles) - min(poles)) + 6.0)
    else:
        center = 0.0
        span = 10.0

    xs = np.linspace(center - span / 2, center + span / 2, 900)

    # Mask points very close to poles so lines don't jump across vertical asymptotes
    if poles:
        for p in poles:
            xs[np.abs(xs - p) < (span / 350.0)] = np.nan

    y_fx = _eval_expr_array(res.fx_expr, xs, y_clip=30.0)
    y_dfx = _eval_expr_array(res.derivative_expr, xs, y_clip=30.0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=y_fx,
            mode="lines",
            name="f(x)",
            line=dict(color="#2563eb", width=3),
            connectgaps=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=y_dfx,
            mode="lines",
            name="f'(x)",
            line=dict(color="#ea580c", width=2.5, dash="dash"),
            connectgaps=False,
        )
    )

    for p in poles:
        fig.add_vline(
            x=p,
            line_width=1.8,
            line_dash="dot",
            line_color="#dc2626",
            annotation_text=f"x = {p:g} (tak terdefinisi)",
            annotation_position="top right",
        )

    fig.add_hline(y=0, line_width=1, line_color="rgba(148,163,184,0.5)")
    fig.add_vline(x=0, line_width=1, line_color="rgba(148,163,184,0.5)")

    fig.update_layout(
        title="Grafik Fungsi f(x) dan Turunan Pertama f'(x)",
        xaxis_title="x",
        yaxis_title="y",
        hovermode="x unified",
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _plot_menu_b(res: PiecewiseResult) -> go.Figure:
    """Create an interactive Plotly chart for the piecewise function around x = a."""
    a_num = float(res.a_val.evalf())
    f_a_num = float(res.f_a.evalf())
    lim_l_num = float(res.limit_left.evalf())
    m_left = float(res.left_branch_slope.evalf())
    m_right = float(res.right_branch_slope.evalf())

    half_span = 4.0
    xs_left = np.linspace(a_num - half_span, a_num - 1e-4, 250)
    xs_right = np.linspace(a_num, a_num + half_span, 250)

    y_left = _eval_expr_array(res.left_expr, xs_left, y_clip=1e4)
    y_right = _eval_expr_array(res.right_expr, xs_right, y_clip=1e4)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=xs_left,
            y=y_left,
            mode="lines",
            name="Cabang kiri (x < a)",
            line=dict(color="#2563eb", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs_right,
            y=y_right,
            mode="lines",
            name="Cabang kanan (x ≥ a)",
            line=dict(color="#059669", width=3),
        )
    )

    # Tangent rays near x = a to visualize slope matching vs corner
    ray_len = 1.1
    xs_tan_l = np.array([a_num - ray_len, a_num])
    ys_tan_l = lim_l_num + m_left * (xs_tan_l - a_num)
    xs_tan_r = np.array([a_num, a_num + ray_len])
    ys_tan_r = f_a_num + m_right * (xs_tan_r - a_num)

    fig.add_trace(
        go.Scatter(
            x=xs_tan_l,
            y=ys_tan_l,
            mode="lines",
            name="Garis singgung kiri",
            line=dict(color="#60a5fa", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs_tan_r,
            y=ys_tan_r,
            mode="lines",
            name="Garis singgung kanan",
            line=dict(color="#34d399", width=2, dash="dot"),
        )
    )

    # Endpoint markers at x = a
    if not res.is_continuous:
        fig.add_trace(
            go.Scatter(
                x=[a_num],
                y=[lim_l_num],
                mode="markers",
                name="Limit kiri (titik terbuka)",
                marker=dict(
                    size=10,
                    color="white",
                    line=dict(color="#2563eb", width=2.5),
                ),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[a_num],
            y=[f_a_num],
            mode="markers",
            name=f"Titik f({a_num:g}) = {f_a_num:g}",
            marker=dict(
                size=11,
                color="#059669" if res.is_differentiable else "#dc2626",
                line=dict(color="white", width=1.5),
            ),
        )
    )

    fig.add_vline(
        x=a_num,
        line_width=1.5,
        line_dash="dash",
        line_color="#64748b",
        annotation_text=f"x = {a_num:g}",
        annotation_position="top left",
    )

    fig.update_layout(
        title=f"Visualisasi Fungsi Potongan di Sekitar x = {a_num:g}",
        xaxis_title="x",
        yaxis_title="f(x)",
        hovermode="x unified",
        height=430,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _init_session_state() -> None:
    defaults = {
        "menu_a_expr": "4x^2 + 3x - 2",
        "pw_left": "x^2",
        "pw_right": "2x - 1",
        "pw_a": "1",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("Panduan Penulisan")
        st.markdown(
            """
            **Aturan Input Ekspresi:**
            - Gunakan variabel `x`.
            - Pangkat ditulis dengan `^`, contoh: `4x^2`.
            - Perkalian implisit didukung: `3x`, `(2x + 1)(x - 3)`.
            - Desimal menggunakan titik (`.`), misalnya `0.5x^2`.
            """
        )
        st.divider()
        st.markdown(
            """
            **3 Bentuk Khusus pada Menu A** *(derajat maks. 2)*:
            1. **Polinomial tunggal**  
               `4x^2 + 3x - 2`
            2. **Hasil kali dua polinomial**  
               `(2x + 1)(x - 3)`
            3. **Hasil bagi dua polinomial**  
               `(x + 1)/(x - 2)`
            """
        )
        st.divider()
        st.markdown(
            """
            **Syarat Diferensiabilitas (Menu B):**
            Fungsi $f(x)$ diferensiabel di $x = a$ jika dan hanya jika:
            1. $f$ **kontinu** di $x = a$:  
               $\\lim_{x \\to a^-} f(x) = \\lim_{x \\to a^+} f(x) = f(a)$
            2. **Turunan kiri = turunan kanan**:  
               $f'_-(a) = f'_+(a)$
            """
        )


def _render_menu_a() -> None:
    st.subheader("Menu A: Kalkulator Turunan Pertama $f'(x)$")
    st.caption(
        "Masukkan fungsi aljabar $f(x)$ dalam salah satu dari 3 bentuk (masing-masing polinomial berderajat maksimal 2)."
    )

    st.write("**Contoh cepat:**")
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("Polinomial: 4x² + 3x - 2", width="stretch"):
        st.session_state["menu_a_expr"] = "4x^2 + 3x - 2"
    if c2.button("Hasil Kali: (2x + 1)(x - 3)", width="stretch"):
        st.session_state["menu_a_expr"] = "(2x + 1)(x - 3)"
    if c3.button("Hasil Bagi: (x + 1)/(x - 2)", width="stretch"):
        st.session_state["menu_a_expr"] = "(x + 1)/(x - 2)"
    if c4.button("Kuadrat Bagi: (x² + 1)/(x² - 4)", width="stretch"):
        st.session_state["menu_a_expr"] = "(x^2 + 1)/(x^2 - 4)"

    with st.form("form_menu_a", clear_on_submit=False):
        col_in, col_btn = st.columns([4, 1])
        with col_in:
            expr_input = st.text_input(
                "Ekspresi fungsi f(x)",
                key="menu_a_expr",
                placeholder="Contoh: 4x^2 + 3x - 2 atau (2x + 1)(x - 3) atau (x + 1)/(x - 2)",
            )
        with col_btn:
            st.write("")
            st.write("")
            st.form_submit_button("Hitung $f'(x)$", type="primary", width="stretch")

    try:
        res = solve_first_derivative(expr_input)
    except ValidationError as exc:
        st.error(f"**Input tidak valid:** {exc}")
        return

    st.markdown(f'<span class="rule-pill">Aturan Terdeteksi: {res.rule_label}</span>', unsafe_allow_html=True)

    m1, m2 = st.columns(2)
    with m1:
        st.info("**Fungsi Awal $f(x)$**")
        st.latex(rf"f(x) = {res.fx_latex}")
    with m2:
        st.success("**Hasil Turunan Pertama $f'(x)$**")
        if res.rule_type == "quotient" and res.undefined_points:
            st.latex(rf"f'(x) = {res.derivative_latex}, \quad {res.domain_note_latex}")
        else:
            st.latex(rf"f'(x) = {res.derivative_latex}")

    st.markdown("**Rumus Acuan yang Digunakan:**")
    st.latex(res.formula_latex)

    if res.rule_type == "quotient":
        if res.undefined_points:
            st.warning(f"**Titik Tidak Terdefinisi (Pembuat Nol Penyebut):** {res.domain_explanation}")
        else:
            st.info(f"**Informasi Domain:** {res.domain_explanation}")
    else:
        st.caption(f"Domain: {res.domain_explanation}")

    st.markdown("#### Langkah-Langkah Penyelesaian")
    for idx, (title, latex_step) in enumerate(res.steps_latex, start=1):
        st.markdown(
            f'<div class="step-card"><div class="step-title">Langkah {idx}: {title}</div></div>',
            unsafe_allow_html=True,
        )
        st.latex(latex_step)

    with st.expander("Lihat Grafik Interaktif f(x) dan f'(x)", expanded=True):
        st.plotly_chart(_plot_menu_a(res), width="stretch")


def _render_menu_b() -> None:
    st.subheader("Menu B: Pemeriksa Diferensiabilitas Fungsi Potongan (*Piecewise*)")
    st.caption(
        "Uji kekontinuan dan diferensiabilitas fungsi potongan dua cabang polinomial (linear/kuadrat) di titik sambung x = a."
    )

    st.write("**Contoh studi kasus:**")
    p1, p2, p3 = st.columns(3)
    if p1.button("Diferensiabel (Mulus) di x = 1", width="stretch"):
        st.session_state["pw_left"] = "x^2"
        st.session_state["pw_right"] = "2x - 1"
        st.session_state["pw_a"] = "1"
    if p2.button("Kontinu tapi Sudut Tajam di x = 1", width="stretch"):
        st.session_state["pw_left"] = "x^2"
        st.session_state["pw_right"] = "3x - 2"
        st.session_state["pw_a"] = "1"
    if p3.button("Tidak Kontinu (Loncat) di x = 1", width="stretch"):
        st.session_state["pw_left"] = "x + 1"
        st.session_state["pw_right"] = "x^2 + 2"
        st.session_state["pw_a"] = "1"

    with st.form("form_menu_b", clear_on_submit=False):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            left_raw = st.text_input(
                "Cabang kiri (untuk x < a)",
                key="pw_left",
                placeholder="Contoh: x^2",
            )
        with c2:
            right_raw = st.text_input(
                "Cabang kanan (untuk x ≥ a)",
                key="pw_right",
                placeholder="Contoh: 2x - 1",
            )
        with c3:
            a_raw = st.text_input(
                "Titik sambung (a)",
                key="pw_a",
                placeholder="Contoh: 1",
            )
        st.form_submit_button("Periksa Diferensiabilitas", type="primary")

    try:
        res = analyze_piecewise(left_raw, right_raw, a_raw)
    except ValidationError as exc:
        st.error(f"**Input tidak valid:** {exc}")
        return

    a_tex = sp.latex(res.a_val)
    st.markdown("**Definisi Fungsi Potongan:**")
    st.latex(
        rf"f(x) = \begin{{cases}} {sp.latex(res.left_expr)}, & x < {a_tex} \\ {sp.latex(res.right_expr)}, & x \ge {a_tex} \end{{cases}}"
    )

    if res.is_differentiable:
        st.success(f"### Kesimpulan: {res.status_title}\n\n{res.reason_summary}\n\n{res.reason_detail}")
    else:
        st.error(f"### Kesimpulan: {res.status_title}\n\n{res.reason_summary}\n\n{res.reason_detail}")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(f"f({a_tex})", str(res.f_a))
    k2.metric("Limit Kiri", str(res.limit_left))
    k3.metric("Limit Kanan", str(res.limit_right))
    k4.metric(
        f"Turunan Kiri f'_-({a_tex})",
        str(res.left_branch_slope) if res.is_continuous else "Tidak ada",
    )
    k5.metric(
        f"Turunan Kanan f'_+({a_tex})",
        str(res.right_branch_slope),
    )

    st.markdown("#### Analisis Runtut Langkah demi Langkah")
    for title, latex_expr, explanation in res.steps:
        st.markdown(
            f'<div class="step-card"><div class="step-title">{title}</div><div>{explanation}</div></div>',
            unsafe_allow_html=True,
        )
        st.latex(latex_expr)

    with st.expander("Lihat Grafik Fungsi Potongan di Sekitar x = a", expanded=True):
        st.plotly_chart(_plot_menu_b(res), width="stretch")


def main() -> None:
    _init_session_state()
    _render_sidebar()

    st.title("📐 Kalkulator Turunan & Diferensiabilitas Fungsi")
    st.markdown(
        "Aplikasi pembelajaran kalkulus diferensial interaktif berbasis **SymPy** untuk menghitung "
        "turunan pertama beserta langkah-langkahnya dan menguji diferensiabilitas fungsi potongan (*piecewise*)."
    )

    tab_a, tab_b = st.tabs(
        [
            "Menu A: Kalkulator Turunan Pertama f'(x)",
            "Menu B: Diferensiabilitas Fungsi Potongan (Piecewise)",
        ]
    )

    with tab_a:
        _render_menu_a()

    with tab_b:
        _render_menu_b()


if __name__ == "__main__":
    main()
