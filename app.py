"""Aplikasi web Streamlit untuk Kalkulator Turunan dan Diferensiabilitas Fungsi."""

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
from ocr_helper import OCRError, extract_math_from_image

st.set_page_config(
    page_title="Turunin!",
    layout="wide",
    initial_sidebar_state="expanded",
)

MENU_A_PRESETS: list[tuple[str, dict[str, str]]] = [
    ("Polinomial: 4x² + 3x - 2", {"menu_a_expr": "4x^2 + 3x - 2"}),
    ("Hasil kali: (2x + 1)(x - 3)", {"menu_a_expr": "(2x + 1)(x - 3)"}),
    ("Hasil bagi: (x + 1)/(x - 2)", {"menu_a_expr": "(x + 1)/(x - 2)"}),
    ("Akar: √(2x + 1)", {"menu_a_expr": "sqrt(2x + 1)"}),
    ("Hasil bagi akar: (x + 1)/√(x - 2)", {"menu_a_expr": "(x + 1)/sqrt(x - 2)"}),
]

MENU_B_PRESETS: list[tuple[str, dict[str, str]]] = [
    (
        "Diferensiabel: x² | 2x - 1 (a = 1)",
        {"pw_left": "x^2", "pw_right": "2x - 1", "pw_a": "1"},
    ),
    (
        "Diferensiabel akar: (1/2)x + 1/2 | √x (a = 1)",
        {"pw_left": "(1/2)x + 1/2", "pw_right": "sqrt(x)", "pw_a": "1"},
    ),
    (
        "Sudut tajam: x² | 3x - 2 (a = 1)",
        {"pw_left": "x^2", "pw_right": "3x - 2", "pw_a": "1"},
    ),
    (
        "Diskontinu: x + 1 | x² + 2 (a = 1)",
        {"pw_left": "x + 1", "pw_right": "x^2 + 2", "pw_a": "1"},
    ),
]


def _eval_expr_array(expr: sp.Expr, xs: np.ndarray, y_clip: float = 40.0) -> np.ndarray:
    """Mengevaluasi ekspresi SymPy pada larik NumPy dan menandai asimtot sebagai NaN."""
    fn = sp.lambdify(X, expr, modules=["numpy"])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        raw = fn(xs)
        arr = np.broadcast_to(np.asarray(raw, dtype=float), xs.shape).copy()
    # Sembunyikan nilai tak hingga dan nilai ekstrem agar grafik tetap terbaca.
    arr[~np.isfinite(arr)] = np.nan
    arr[np.abs(arr) > y_clip] = np.nan
    return arr


def _configure_chart(fig: go.Figure, title: str, y_title: str, height: int = 400) -> go.Figure:
    """Menerapkan tata letak standar pada grafik Plotly."""
    fig.update_layout(
        title=title,
        xaxis_title="x",
        yaxis_title=y_title,
        hovermode="x unified",
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _plot_menu_a(res: DerivativeResult) -> go.Figure:
    """Membuat grafik f(x) dan f'(x) beserta garis titik tidak terdefinisi."""
    poles = [float(p.evalf()) for p in res.undefined_points]
    center = float(np.mean(poles)) if poles else 0.0
    span = max(6.0, (max(poles) - min(poles)) + 6.0) if poles else 10.0

    # Sisipkan NaN di sekitar titik pembuat nol penyebut agar garis grafik tidak melompat melintasi asimtot
    xs = np.linspace(center - span / 2, center + span / 2, 900)
    for p in poles:
        xs[np.abs(xs - p) < (span / 350.0)] = np.nan

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=_eval_expr_array(res.fx_expr, xs, y_clip=30.0),
            mode="lines",
            name="f(x)",
            line=dict(color="#2563eb", width=2.5),
            connectgaps=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=_eval_expr_array(res.derivative_expr, xs, y_clip=30.0),
            mode="lines",
            name="f'(x)",
            line=dict(color="#ea580c", width=2, dash="dash"),
            connectgaps=False,
        )
    )

    for p in poles:
        fig.add_vline(
            x=p,
            line_width=1.5,
            line_dash="dot",
            line_color="#dc2626",
            annotation_text=f"x = {p:g} (tak terdefinisi)",
            annotation_position="top right",
        )

    fig.add_hline(y=0, line_width=1, line_color="rgba(148,163,184,0.5)")
    fig.add_vline(x=0, line_width=1, line_color="rgba(148,163,184,0.5)")
    return _configure_chart(fig, "Grafik f(x) dan f'(x)", "y", height=400)


def _plot_menu_b(res: PiecewiseResult) -> go.Figure:
    """Membuat grafik fungsi potongan dan garis singgung kiri/kanan di sekitar x = a."""
    a_num = float(res.a_val.evalf())
    f_a_num = float(res.f_a.evalf())
    lim_l_num = float(res.limit_left.evalf())
    m_left = float(res.left_branch_slope.evalf())
    m_right = float(res.right_branch_slope.evalf())

    half_span = 4.0
    # Pisahkan sampel kiri dan kanan supaya grafik tidak menyambungkan cabang melewati x = a.
    xs_left = np.linspace(a_num - half_span, a_num - 1e-4, 250)
    xs_right = np.linspace(a_num, a_num + half_span, 250)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs_left,
            y=_eval_expr_array(res.left_expr, xs_left, y_clip=1e4),
            mode="lines",
            name="Cabang kiri (x < a)",
            line=dict(color="#2563eb", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs_right,
            y=_eval_expr_array(res.right_expr, xs_right, y_clip=1e4),
            mode="lines",
            name="Cabang kanan (x ≥ a)",
            line=dict(color="#059669", width=2.5),
        )
    )

    # Gambar sinar garis singgung kiri/kanan hanya bila kemiringan berhingga (bukan garis singgung vertikal)
    ray_len = 1.1
    if np.isfinite(m_left):
        xs_tan_l = np.array([a_num - ray_len, a_num])
        fig.add_trace(
            go.Scatter(
                x=xs_tan_l,
                y=lim_l_num + m_left * (xs_tan_l - a_num),
                mode="lines",
                name="Garis singgung kiri",
                line=dict(color="#60a5fa", width=1.8, dash="dot"),
            )
        )
    if np.isfinite(m_right):
        xs_tan_r = np.array([a_num, a_num + ray_len])
        fig.add_trace(
            go.Scatter(
                x=xs_tan_r,
                y=f_a_num + m_right * (xs_tan_r - a_num),
                mode="lines",
                name="Garis singgung kanan",
                line=dict(color="#34d399", width=1.8, dash="dot"),
            )
        )

    if not res.is_continuous:
        fig.add_trace(
            go.Scatter(
                x=[a_num],
                y=[lim_l_num],
                mode="markers",
                name="Limit kiri (titik terbuka)",
                marker=dict(size=9, color="white", line=dict(color="#2563eb", width=2.5)),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[a_num],
            y=[f_a_num],
            mode="markers",
            name=f"f({a_num:g}) = {f_a_num:g}",
            marker=dict(
                size=10,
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
    return _configure_chart(
        fig, f"Grafik Fungsi Potongan di Sekitar x = {a_num:g}", "f(x)", height=410
    )


def _render_preset_popover(presets: list[tuple[str, dict[str, str]]], prefix: str) -> None:
    """Menampilkan tombol dropdown contoh cepat untuk mengisi form input."""
    with st.popover("Contoh cepat"):
        for idx, (label, values) in enumerate(presets, start=1):
            if st.button(label, key=f"{prefix}_{idx}", width="stretch"):
                st.session_state.update(values)


def _init_session_state() -> None:
    """Menginisialisasi nilai bawaan state input dan hasil OCR pada sesi Streamlit."""
    defaults = {
        "menu_a_expr": "4x^2 + 3x - 2",
        "pw_left": "x^2",
        "pw_right": "2x - 1",
        "pw_a": "1",
        "ocr_ready": False,
        "ocr_raw": "",
        "ocr_engine": "",
        "ocr_target_menu": "Menu A",
        "ocr_fx": "",
        "ocr_left": "",
        "ocr_right": "",
        "ocr_a": "1",
    }
    for key, val in defaults.items():
        # Pertahankan isian yang sudah dibuat pengguna selama sesi berlangsung.
        if key not in st.session_state:
            st.session_state[key] = val


def _render_sidebar() -> None:
    """Menampilkan panduan penulisan ekspresi dan syarat diferensiabilitas di sidebar."""
    with st.sidebar:
        st.header("Panduan Input")
        st.markdown(
            """
            - Variabel yang diterima hanya `x`.
            - Pangkat ditulis dengan `^`, misalnya `4x^2` atau `x^(1/2)`.
            - Bentuk akar ditulis `sqrt(...)`, `√(...)`, atau `akar(...)`, misalnya `sqrt(x + 1)` atau `√x`.
            - Perkalian implisit didukung: `3x`, `(2x + 1)(x - 3)`, `2√x`.
            - Desimal menggunakan titik (`.`), misalnya `0.5x^2`.
            """
        )
        st.divider()
        st.markdown(
            """
            **Bentuk Menu A** (derajat maks. 2):
            1. Polinomial tunggal: `4x^2 + 3x - 2`
            2. Hasil kali dua polinomial: `(2x + 1)(x - 3)`
            3. Hasil bagi dua polinomial: `(x + 1)/(x - 2)`
            """
        )
        st.divider()
        st.markdown(
            """
            **Syarat Diferensiabel di $x = a$ (Menu B):**
            1. Kontinu: $\\lim_{x \\to a^-} f(x) = \\lim_{x \\to a^+} f(x) = f(a)$
            2. Turunan satu sisi sama: $f'_-(a) = f'_+(a)$
            """
        )

#render panel foto soal
def _render_photo_scanner() -> None:
    """Menampilkan panel unggah/kamera foto soal dan memindahkan hasilnya ke kalkulator."""
    with st.expander("Foto Soal (Unggah Gambar atau Kamera)", expanded=False):
        source_mode = st.radio(
            "Sumber gambar",
            ["Unggah gambar", "Kamera"],
            horizontal=True,
            key="ocr_source_mode",
        )

        uploaded = None
        if source_mode == "Unggah gambar":
            uploaded = st.file_uploader(
                "Pilih foto soal (PNG, JPG, WEBP)",
                type=["png", "jpg", "jpeg", "webp"],
                key="ocr_file_uploader",
            )
        else:
            uploaded = st.camera_input("Ambil foto soal", key="ocr_camera_input")

        if uploaded is not None:
            col_img, col_act = st.columns([1, 2])
            with col_img:
                st.image(uploaded, caption="Pratinjau foto", width=280)
            with col_act:
                if st.button("Baca Soal dari Foto", type="primary", key="btn_read_ocr"):
                    try:
                        ocr_res = extract_math_from_image(
                            uploaded.getvalue(),
                            mime_type=uploaded.type or "image/png",
                        )
                        # Simpan hasil agar ekspresi dapat diperiksa dan diedit sebelum dipakai.
                        st.session_state["ocr_ready"] = True
                        st.session_state["ocr_raw"] = ocr_res.raw_text
                        st.session_state["ocr_engine"] = ocr_res.engine_label
                        st.session_state["ocr_target_menu"] = (
                            "Menu B" if ocr_res.detected_menu == "B" else "Menu A"
                        )
                        st.session_state["ocr_fx"] = ocr_res.fx_expr
                        st.session_state["ocr_left"] = ocr_res.left_expr
                        st.session_state["ocr_right"] = ocr_res.right_expr
                        st.session_state["ocr_a"] = ocr_res.a_val or "1"
                    except OCRError as exc:
                        st.error(str(exc))

        if st.session_state.get("ocr_ready"):
            st.caption(
                f"Mesin pembaca: {st.session_state['ocr_engine']}. "
                "Periksa dan perbaiki ekspresi di bawah ini jika perlu sebelum diterapkan."
            )
            if st.session_state["ocr_raw"]:
                st.code(st.session_state["ocr_raw"], language="text")

            target = st.radio(
                "Terapkan ke",
                ["Menu A", "Menu B"],
                horizontal=True,
                key="ocr_target_menu",
            )
            if target == "Menu A":
                edited_fx = st.text_input("Ekspresi f(x) terbaca", key="ocr_fx")
                if st.button("Terapkan ke Menu A", key="btn_apply_ocr_a"):
                    st.session_state["menu_a_expr"] = edited_fx
                    st.rerun()
            else:
                c1, c2, c3 = st.columns([2, 2, 1])
                edited_left = c1.text_input("Cabang kiri terbaca (x < a)", key="ocr_left")
                edited_right = c2.text_input("Cabang kanan terbaca (x ≥ a)", key="ocr_right")
                edited_a = c3.text_input("Titik a terbaca", key="ocr_a")
                if st.button("Terapkan ke Menu B", key="btn_apply_ocr_b"):
                    st.session_state["pw_left"] = edited_left
                    st.session_state["pw_right"] = edited_right
                    st.session_state["pw_a"] = edited_a
                    st.rerun()

#render ui menu a
def _render_menu_a() -> None:
    """Merender antarmuka Menu A untuk menghitung turunan pertama beserta langkah dan grafiknya."""
    st.subheader("Kalkulator Turunan Pertama f'(x)")
    st.caption(
        "Menerima polinomial tunggal, bentuk akar (sqrt/√), hasil kali dua komponen, atau hasil bagi dua komponen (derajat maks. 2)."
    )

    _render_preset_popover(MENU_A_PRESETS, "preset_a")

    with st.form("form_menu_a", clear_on_submit=False):
        col_in, col_btn = st.columns([4, 1])
        with col_in:
            expr_input = st.text_input(
                "Ekspresi f(x)",
                key="menu_a_expr",
                placeholder="Contoh: 4x^2 + 3x - 2, sqrt(2x + 1), (2x + 1)(x - 3), atau (x + 1)/√(x - 2)",
            )
        with col_btn:
            st.write("")
            st.write("")
            st.form_submit_button("Hitung f'(x)", type="primary", width="stretch")

    try:
        res = solve_first_derivative(expr_input)
    except ValidationError as exc:
        # Tampilkan alasan penolakan input dan hentikan render hasil yang tidak tersedia.
        st.error(f"Input tidak valid: {exc}")
        return

    st.markdown(f"**Aturan:** {res.rule_label}")

    m1, m2 = st.columns(2)
    with m1:
        with st.container(border=True):
            st.markdown("**Fungsi f(x)**")
            st.latex(rf"f(x) = {res.fx_latex}")
    with m2:
        with st.container(border=True):
            st.markdown("**Turunan Pertama f'(x)**")
            if res.domain_note_latex != r"x \in \mathbb{R}":
                st.latex(rf"f'(x) = {res.derivative_latex}, \quad {res.domain_note_latex}")
            else:
                st.latex(rf"f'(x) = {res.derivative_latex}")

    st.markdown("**Rumus Acuan**")
    st.latex(res.formula_latex)

    if res.domain_note_latex != r"x \in \mathbb{R}":
        st.warning(f"Batasan Domain: {res.domain_explanation}")
    else:
        st.caption(f"Domain: {res.domain_explanation}")

    st.markdown("#### Langkah Penyelesaian")
    for idx, (title, latex_step) in enumerate(res.steps_latex, start=1):
        with st.container(border=True):
            st.markdown(f"**{idx}. {title}**")
            st.latex(latex_step)

    with st.expander("Grafik f(x) dan f'(x)", expanded=True):
        st.plotly_chart(_plot_menu_a(res), width="stretch")

#render ui menu b
def _render_menu_b() -> None:
    """Merender antarmuka Menu B untuk menguji kontinuitas dan diferensiabilitas fungsi potongan."""
    st.subheader("Pemeriksa Diferensiabilitas Fungsi Potongan")
    st.caption(
        "Cabang kiri (x < a) dan cabang kanan (x ≥ a) berupa polinomial (maks. derajat 2) atau bentuk akar."
    )

    _render_preset_popover(MENU_B_PRESETS, "preset_b")

    with st.form("form_menu_b", clear_on_submit=False):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            left_raw = st.text_input(
                "Cabang kiri (x < a)",
                key="pw_left",
                placeholder="Contoh: x^2",
            )
        with c2:
            right_raw = st.text_input(
                "Cabang kanan (x ≥ a)",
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
        # Jangan tampilkan hasil analisis jika salah satu input tidak valid.
        st.error(f"Input tidak valid: {exc}")
        return

    a_tex = sp.latex(res.a_val)
    st.markdown("**Fungsi Potongan**")
    st.latex(
        rf"f(x) = \begin{{cases}} {sp.latex(res.left_expr)}, & x < {a_tex} \\ {sp.latex(res.right_expr)}, & x \ge {a_tex} \end{{cases}}"
    )

    verdict = f"**{res.status_title}**\n\n{res.reason_summary} {res.reason_detail}"
    if res.is_differentiable:
        st.success(verdict)
    else:
        st.error(verdict)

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

    st.markdown("#### Langkah Pemeriksaan")
    for title, latex_expr, explanation in res.steps:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(explanation)
            st.latex(latex_expr)

    with st.expander("Grafik di sekitar x = a", expanded=True):
        st.plotly_chart(_plot_menu_b(res), width="stretch")


#paling utamanya ini
def main() -> None:
    """Menjalankan aplikasi utama Turunin beserta panel Foto Soal dan dua tab kalkulator."""
    _init_session_state()
    _render_sidebar()

    st.title("Turunin!")
    st.caption("Kalkulator Turunan dan Diferensiabilitas Fungsi")
    _render_photo_scanner()

    #tab menu
    tab_a, tab_b = st.tabs(
        [
            "Menu A: Turunan Pertama f'(x)",
            "Menu B: Diferensiabilitas Fungsi Potongan",
        ]
    )

    with tab_a:
        _render_menu_a()

    with tab_b:
        _render_menu_b()


if __name__ == "__main__":
    main()
