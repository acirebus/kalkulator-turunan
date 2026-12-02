# Kalkulator Turunan dan Diferensiabilitas Fungsi

Aplikasi web interaktif berbasis **Python**, **Streamlit**, dan **SymPy** untuk menyelesaikan studi kasus turunan pertama fungsi aljabar dan uji diferensiabilitas fungsi potongan (*piecewise*).

## Fitur Utama

1. **Menu A: Kalkulator Turunan Pertama $f'(x)$**
   - Mendukung 3 bentuk fungsi aljabar (masing-masing polinomial berderajat maksimal 2):
     - Polinomial tunggal, contoh: `4x^2 + 3x - 2`
     - Hasil kali dua polinomial, contoh: `(2x + 1)(x - 3)`
     - Hasil bagi dua polinomial, contoh: `(x + 1)/(x - 2)`
   - Deteksi otomatis aturan turunan (aturan pangkat, aturan hasil kali, atau aturan hasil bagi).
   - Langkah penyelesaian runtut dalam notasi LaTeX.
   - Deteksi eksplisit pembuat nol penyebut (titik tidak terdefinisi) untuk bentuk hasil bagi.
   - Grafik interaktif $f(x)$ dan $f'(x)$.

2. **Menu B: Pemeriksa Diferensiabilitas Fungsi Potongan (*Piecewise*)**
   - Input cabang kiri ($x < a$), cabang kanan ($x \ge a$), dan titik sambung $a$.
   - Menghitung $f(a)$, limit kiri $\lim_{x \to a^-} f(x)$, limit kanan $\lim_{x \to a^+} f(x)$, status kontinuitas, serta turunan kiri $f'_-(a)$ dan turunan kanan $f'_+(a)$.
   - Kesimpulan diferensiabilitas beserta alasan matematis dan visualisasi grafik di sekitar $x = a$.

## Cara Menjalankan

```powershell
cd C:\Users\Jefrihusaeni\kalkulator-turunan
.\.venv\Scripts\streamlit.exe run app.py
```

## Menjalankan Pengujian

```powershell
cd C:\Users\Jefrihusaeni\kalkulator-turunan
.\.venv\Scripts\pytest.exe -v
```
