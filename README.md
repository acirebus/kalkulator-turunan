# Kalkulator Turunan dan Diferensiabilitas Fungsi

Aplikasi Streamlit dan SymPy untuk menghitung turunan pertama fungsi aljabar serta memeriksa diferensiabilitas fungsi potongan (*piecewise*).

## Berkas Proyek

- `app.py` — antarmuka Streamlit untuk Menu A, Menu B, dan grafik Plotly.
- `calculator.py` — parsing aman via `sympy.parsing.sympy_parser`, perhitungan turunan, dan pemeriksaan diferensiabilitas.
- `test_calculator.py` — pengujian unit dengan `pytest`.
- `requirements.txt` — daftar paket Python yang diperlukan.

## Ruang Lingkup

1. **Menu A (Turunan Pertama)**:
   - Polinomial tunggal, contoh: `4x^2 + 3x - 2` (aturan pangkat).
   - Hasil kali dua polinomial, contoh: `(2x + 1)(x - 3)` (aturan hasil kali).
   - Hasil bagi dua polinomial, contoh: `(x + 1)/(x - 2)` (aturan hasil bagi, termasuk pembuat nol penyebut).
   - Derajat polinomial dibatasi maksimal 2.

2. **Menu B (Diferensiabilitas Fungsi Potongan)**:
   - Cabang kiri ($x < a$) dan cabang kanan ($x \ge a$) berupa polinomial linear atau kuadrat.
   - Menghitung $f(a)$, limit kiri dan kanan, status kontinuitas, serta turunan kiri dan kanan di $x = a$.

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
