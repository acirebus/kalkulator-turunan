# Turunin

Kalkulator Turunan dan Diferensiabilitas Fungsi berbasis Streamlit dan SymPy (termasuk pembacaan soal dari foto).

## Berkas Proyek

- `app.py` — antarmuka Streamlit untuk Foto Soal, Menu A, Menu B, dan grafik Plotly.
- `calculator.py` — parsing aman via `sympy.parsing.sympy_parser`, perhitungan turunan, dan pemeriksaan diferensiabilitas.
- `ocr_helper.py` — ekstraksi ekspresi dari foto soal menggunakan RapidOCR (offline) atau opsional Gemini Vision API.
- `test_calculator.py` — pengujian unit dengan `pytest`.
- `requirements.txt` — daftar paket Python yang diperlukan.

## Ruang Lingkup

1. **Menu A (Turunan Pertama)**:
   - Polinomial tunggal dan bentuk akar, contoh: `4x^2 + 3x - 2`, `sqrt(2x + 1)`, `√x` (aturan pangkat/rantai).
   - Hasil kali dua komponen, contoh: `(2x + 1)(x - 3)`, `x*sqrt(x + 1)` (aturan hasil kali).
   - Hasil bagi dua komponen, contoh: `(x + 1)/(x - 2)`, `(x + 1)/sqrt(x - 2)` (aturan hasil bagi, termasuk domain & pembuat nol penyebut).
   - Polinomial penyusun dibatasi maksimal derajat 2.

2. **Menu B (Diferensiabilitas Fungsi Potongan)**:
   - Cabang kiri ($x < a$) dan cabang kanan ($x \ge a$) berupa polinomial atau bentuk akar, serta titik sambung $a$ yang mendukung nilai akar (misal `sqrt(2)`).
   - Menghitung $f(a)$, limit kiri dan kanan, status kontinuitas, serta turunan kiri dan kanan di $x = a$.

3. **Foto Soal (Unggah / Kamera)**:
   - Membaca otomatis `GEMINI_API_KEY` dari `st.secrets` (`.streamlit/secrets.toml` saat lokal atau *Settings -> Secrets* saat deploy) maupun variabel lingkungan `GEMINI_API_KEY`, dengan fallback ke RapidOCR (offline) bila key belum diatur.
   - Lihat [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) untuk contoh konfigurasi key developer.

## Cara Menjalankan

```powershell
cd C:\Users\Jefrihusaeni\kalkulator-turunan
.\.venv\Scripts\streamlit.exe run app.py
```

## Pengujian

```powershell
cd C:\Users\Jefrihusaeni\kalkulator-turunan
.\.venv\Scripts\pytest.exe -v
```
