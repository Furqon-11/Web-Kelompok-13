# ML Model Studio – Kelompok 13

Aplikasi Streamlit untuk mencoba model Machine Learning hasil praktikum Kelompok 13.

Anggota:
1. Moh. Furqon Trifansyah
2. Muhammad Abdurrohman
3. Ahmad Jihan Syah Fawa

## Cara Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Buka alamat yang muncul di terminal (biasanya http://localhost:8501).

## Isi Aplikasi

| Algoritma | Dataset | Pengaturan (sama dengan notebook) |
|---|---|---|
| KNN | Balance Scale | K = 14, split 80:20, random_state = 0 |
| KNN | Iris | K = 5, split 80:20, random_state = 0 |
| Gaussian Naive Bayes | Balance Scale | split 80:20, random_state = 0 |
| Gaussian Naive Bayes | Iris | split 70:30, random_state = 0 |
| Linear Regression | Harga Rumah | split 80:20, random_state = 0 |
| Linear Regression | Concrete Data | duplikat dihapus, split 80:20, random_state = 42 |
| K-Means | Iris | K = 3, seluruh data |

Dataset ada di folder `data/`. File `Concrete_Data.xls` diubah ke `Concrete_Data.csv`
(isi sama) supaya tidak perlu library tambahan.
