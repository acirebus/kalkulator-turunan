"""Modul pembacaan soal matematika dari gambar (offline RapidOCR atau Gemini Vision dengan token yang disediakan Developer)."""

from __future__ import annotations

import io
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from PIL import Image

_REPLACEMENTS = str.maketrans({
    "−": "-",
    "–": "-",
    "—": "-",
    "×": "*",
    "·": "*",
    "÷": "/",
    "²": "^2",
    "³": "^3",
    "¹": "^1",
    "⁰": "^0",
    "≤": "<=",
    "≥": ">=",
})

_PREFIX_RE = re.compile(r"^\s*(?:[fgh]\s*\(\s*x\s*\)|y)\s*=\s*", re.IGNORECASE)


@dataclass
class OCRResult:
    """Hasil ekstraksi ekspresi matematika dari foto soal."""

    raw_text: str
    detected_menu: Literal["A", "B"]
    engine_label: str
    fx_expr: str = ""
    left_expr: str = ""
    right_expr: str = ""
    a_val: str = ""


class OCRError(RuntimeError):
    """Error saat membaca atau memproses gambar soal."""


@lru_cache(maxsize=1)
def _get_rapid_ocr():
    """Memuat mesin RapidOCR secara lazy agar hanya diinisialisasi satu kali."""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def normalize_ocr_math(text: str) -> str:
    """Merapikan karakter matematika umum hasil pembacaan OCR."""
    # 1. Ubah simbol matematika dari foto ke operator teks yang dikenal kalkulator.
    cleaned = text.strip().translate(_REPLACEMENTS)
    # 2. Hilangkan awalan fungsi, ubah akar, lalu rapikan spasi dan penulisan pangkat.
    cleaned = _PREFIX_RE.sub("", cleaned).strip()
    cleaned = re.sub(r"√\s*\(", " sqrt(", cleaned)
    cleaned = re.sub(r"√\s*(\d+(?:\.\d+)?)", r" sqrt(\1) ", cleaned)
    cleaned = re.sub(r"√\s*([a-zA-Z]+)", r" sqrt(\1) ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Rapikan spasi di sekitar tanda pangkat, misal '4 x ^ 2' -> '4x^2'
    cleaned = re.sub(r"\s*\^\s*", "^", cleaned)
    cleaned = re.sub(r"(\d)\s+([xX])\b", r"\1\2", cleaned)
    return cleaned.strip()


def _parse_offline_lines(lines: list[str]) -> tuple[Literal["A", "B"], str, str, str, str]:
    """Mencoba memetakan baris teks hasil OCR ke Menu A atau Menu B."""
    # 1. Gabungkan hasil OCR agar pola fungsi potongan bisa dicari lintas baris.
    joined = "\n".join(lines).strip()
    joined_norm = joined.translate(_REPLACEMENTS)

    # 2. Jika ditemukan kedua syarat cabang, ambil ekspresi kiri, kanan, dan titik a.
    left_match = re.search(
        r"(.+?)(?:,|;|untuk|if|jika)?\s*x\s*<\s*([-+]?\d+(?:[./]\d+)?)",
        joined_norm,
        re.IGNORECASE,
    )
    right_match = re.search(
        r"(.+?)(?:,|;|untuk|if|jika)?\s*x\s*(?:>=|>)\s*([-+]?\d+(?:[./]\d+)?)",
        joined_norm,
        re.IGNORECASE,
    )
    if left_match and right_match:
        left_expr = normalize_ocr_math(left_match.group(1).lstrip("{ "))
        right_expr = normalize_ocr_math(right_match.group(1).lstrip("{ "))
        a_val = right_match.group(2).strip()
        return "B", "", left_expr, right_expr, a_val

    # 3. Jika bukan fungsi potongan, anggap gabungan teks sebagai ekspresi Menu A.
    candidate = normalize_ocr_math(" ".join(lines))
    return "A", candidate, "", "", ""


#Ekstrak teks menggunakan RapidOCR (optical character recognition) bila gemini API mati
def _extract_with_rapidocr(image_bytes: bytes) -> OCRResult:
    """Membaca teks soal menggunakan RapidOCR (offline)."""
    try:
        # 1. Buka gambar dan ubah ke RGB, format yang dibutuhkan mesin OCR.
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise OCRError("File gambar tidak dapat dibuka atau rusak.") from exc

    # 2. Ambil mesin OCR yang sudah di-cache, lalu kenali teks pada gambar.
    ocr = _get_rapid_ocr()
    result, _ = ocr(np.array(img))

    if not result:
        raise OCRError(
            "Tidak ada teks yang terbaca pada gambar. Pastikan foto cukup terang, fokus, dan tidak miring."
        )

    # 3. Urutkan blok dari atas ke bawah dan buang blok teks yang kosong.
    sorted_items = sorted(result, key=lambda item: min(pt[1] for pt in item[0]))
    lines = [item[1].strip() for item in sorted_items if item[1] and item[1].strip()]
    raw_text = "\n".join(lines)

    # 4. Tentukan jenis menu dan rapikan ekspresi hasil pengenalan.
    menu, fx, left_e, right_e, a_v = _parse_offline_lines(lines)
    # 5. Kemas teks asli dan hasil pemetaan dalam satu objek.
    return OCRResult(
        raw_text=raw_text,
        detected_menu=menu,
        engine_label="RapidOCR (Offline)",
        fx_expr=fx,
        left_expr=left_e,
        right_expr=right_e,
        a_val=a_v,
    )

#Ekstrak teks menggunakan Gemini Vision API dengan kunci API yang disediakan sy
def _extract_with_gemini(image_bytes: bytes, mime_type: str, api_key: str) -> OCRResult:
    """Membaca ekspresi matematika dari gambar menggunakan Gemini Vision API."""
    #library Gemini Vision API
    from google import genai
    from google.genai import types

    # 1. Susun instruksi agar Gemini mengembalikan ekspresi dalam format JSON yang konsisten.
    prompt = (
        "Baca soal matematika pada gambar ini lalu ekstrak ke format JSON valid tanpa markdown.\n"
        "Aturan penulisan ekspresi:\n"
        "- Gunakan variabel x, pangkat dengan '^' (contoh: 4x^2 + 3x - 2), akar kuadrat dengan 'sqrt(...)' (contoh: sqrt(x + 1)), hasil kali (2x + 1)(x - 3), dan pembagian dengan '/' (contoh: (x + 1)/(x - 2)).\n"
        "- Jika soal berisi satu fungsi aljabar f(x) untuk dicari turunannya, isi:\n"
        '  {"menu": "A", "fx": "...", "left": "", "right": "", "a": "", "raw_text": "..."}\n'
        "- Jika soal berisi fungsi potongan (piecewise) dua cabang (x < a dan x >= a), isi:\n"
        '  {"menu": "B", "fx": "", "left": "...", "right": "...", "a": "...", "raw_text": "..."}\n'
        "Kembalikan HANYA objek JSON."
    )
    # 2. Kirim gambar dan instruksi ke Gemini; ubah kegagalan layanan menjadi OCRError.
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                prompt,
            ],
        )
    except Exception as exc:
        raise OCRError(f"Gagal memanggil Gemini Vision API: {exc}") from exc

    # 3. Ambil teks respons dan hapus pagar Markdown jika ada.
    text = (response.text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()

    # 4. Ubah respons JSON menjadi data Python; laporkan jika formatnya tidak valid.
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise OCRError(
            f"Respons Vision API tidak berbentuk JSON yang valid: {text}"
        ) from exc

    # 5. Pastikan jenis menu valid, rapikan ekspresi, lalu kemas hasil OCR.
    menu: Literal["A", "B"] = "B" if str(data.get("menu", "A")).upper() == "B" else "A"
    return OCRResult(
        raw_text=str(data.get("raw_text", "")),
        detected_menu=menu,
        engine_label="Gemini Vision API",
        fx_expr=normalize_ocr_math(str(data.get("fx", ""))),
        left_expr=normalize_ocr_math(str(data.get("left", ""))),
        right_expr=normalize_ocr_math(str(data.get("right", ""))),
        a_val=str(data.get("a", "")).strip(),
    )


def _resolve_gemini_api_key(explicit_key: str | None = None) -> str:
    """Mengambil API key Gemini secara berurutan dari argumen, st.secrets, atau variabel lingkungan."""
    # 1. Dahulukan kunci yang diberikan langsung oleh pemanggil.
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    try:
        import streamlit as st

        # 2. Jika tidak ada, coba rahasia konfigurasi Streamlit.
        secret_val = st.secrets.get("GEMINI_API_KEY", "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass

    # 3. Terakhir, coba variabel lingkungan.
    return os.environ.get("GEMINI_API_KEY", "").strip()


def extract_math_from_image(
    image_bytes: bytes,
    mime_type: str = "image/png",
    gemini_api_key: str | None = None,
) -> OCRResult:
    """Mengekstrak ekspresi matematika dari foto soal (Gemini Vision jika tersedia, atau RapidOCR offline)."""
    # 1. Cari kunci Gemini: argumen langsung, secrets Streamlit, lalu variabel lingkungan.
    key = _resolve_gemini_api_key(gemini_api_key)
    if key:
        # 2a. Jika kunci tersedia, proses gambar menggunakan Gemini Vision.
        return _extract_with_gemini(image_bytes, mime_type=mime_type, api_key=key)
    # 2b. Tanpa kunci, lanjutkan dengan RapidOCR yang berjalan secara offline.
    return _extract_with_rapidocr(image_bytes)
