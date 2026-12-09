# Simulasi Logika Fuzzy Metode Mamdani untuk Klasifikasi Tingkat Kematangan Mangga

Kode sumber pendamping artikel ilmiah *Simulasi Logika Fuzzy Metode Mamdani untuk Klasifikasi Tingkat Kematangan Mangga Berdasarkan Indeks Hue*.

Skrip ini menghitung seluruh angka yang dilaporkan di artikel (Tabel 7-10): fuzzifikasi, inferensi Mamdani, defuzzifikasi centroid, tiga metode pembanding (keanggotaan maksimum, Sugeno orde nol, k-NN), metrik evaluasi, dan analisis sensitivitas.

**Catatan:** data yang dipakai adalah 15 data simulasi (sintetis) yang dibuat penulis, bukan hasil pengukuran buah sebenarnya.

## Cara menjalankan

Butuh Python 3 dan pustaka NumPy.

```bash
pip install -r requirements.txt
python fuzzy_mangga.py
```

Keluaran mencakup nilai z* tiap sampel, kelas hasil klasifikasi, confusion matrix, macro precision/recall/F1 tiap metode, dan hasil sensitivitas parameter (geser -5 dan +5).

## Hasil utama yang akan tercetak

| Metode | Kesesuaian |
|---|---|
| Mamdani | 80,0% (12 dari 15), macro-F1 0,78 |
| Keanggotaan maksimum | 86,7% |
| Sugeno orde nol | 86,7% |
| k-NN (k=3, LOO) | 100,0% |

## Penulis

Aidah Aura Zahra, Bagus Setiyawan, Maulana Baskara, Muhammad Nasrudin, Najwa Farida
Program Studi Teknologi Industri Pertanian, Fakultas Pertanian, Universitas Lambung Mangkurat, Banjarbaru, Indonesia.

## Lisensi

MIT (lihat berkas `LICENSE`).
