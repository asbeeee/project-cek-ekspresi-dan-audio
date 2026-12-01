# Ringkasan evaluasi luring — audio per berkas

Angka di bawah dihitung ulang dari berkas prediksi. Salin tabel yang diperlukan ke BAB V.

## 5.2.1 Model wajah (YOLOv8n-cls), data uji

| Kelas | Precision | Recall | F1-score | Jumlah data |
|---|---|---|---|---|
| Marah | 0,63 | 0,59 | 0,61 | 1.076 |
| Jijik | 0,45 | 0,28 | 0,34 | 743 |
| Takut | 0,64 | 0,41 | 0,50 | 734 |
| Senang | 0,81 | 0,82 | 0,82 | 2.030 |
| Netral | 0,53 | 0,65 | 0,58 | 1.760 |
| Sedih | 0,60 | 0,58 | 0,59 | 1.767 |
| Terkejut | 0,66 | 0,76 | 0,70 | 1.512 |
| Rata-rata makro | 0,62 | 0,58 | 0,59 | 9.622 |
| Akurasi | | | 63,56% | 9.622 |

Gambar: `cm_visual_test.png`. Kelas dengan F1 terendah: Jijik.

## 5.2.2 Model suara (CNN-MFCC), data uji — audio per berkas

| Kelas | Precision | Recall | F1-score | Jumlah data |
|---|---|---|---|---|
| Marah | 0,64 | 0,83 | 0,73 | 289 |
| Jijik | 0,52 | 0,65 | 0,58 | 289 |
| Takut | 0,72 | 0,45 | 0,56 | 289 |
| Senang | 0,60 | 0,59 | 0,59 | 289 |
| Netral | 0,73 | 0,59 | 0,65 | 285 |
| Sedih | 0,62 | 0,65 | 0,63 | 289 |
| Terkejut | 0,90 | 0,90 | 0,90 | 99 |
| Rata-rata makro | 0,68 | 0,67 | 0,66 | 1.829 |
| Akurasi | | | 64,19% | 1.829 |

Gambar: `cm_audio_test.png`. Kelas dengan F1 terendah: Takut.

## 5.2.3 Penggabungan modalitas — audio per berkas

α dipilih pada **data validasi**: α = 0,45 (akurasi validasi 80,26%). Nilai α ini kemudian dipakai sekali pada data uji. Hasil adalah rata-rata 5 kali pemasangan acak (± simpangan baku).

| Konfigurasi | α | Akurasi uji | F1-score makro |
|---|---|---|---|
| Visual saja | 1,00 | 63,56% ± 0,00 | 0,59 |
| Audio saja | 0,00 | 66,98% ± 0,08 | 0,65 |
| Purwarupa (α tetap) | 0,50 | 80,79% ± 0,22 | 0,78 |
| Penggabungan, α dipilih pada validasi | 0,45 | 80,77% ± 0,14 | 0,78 |

Pasangan uji: 9.622 pasangan dari 1.829 sampel suara unik (setiap sampel suara dipakai rata-rata 5,3 kali).
Sebagai pembanding saja (jangan dilaporkan sebagai hasil): α terbaik bila dipilih langsung di data uji = 0,50 dengan akurasi 80,79%.

Gambar: `sapuan_alpha.png`, `cm_fusi_test.png`. Tabel per kelas: `laporan_fusi_test.csv`.

Per kelas pada α dipilih (pemasangan pertama, sehingga akurasinya bisa sedikit berbeda dari rata-rata):

| Kelas | Precision | Recall | F1-score | Jumlah data |
|---|---|---|---|---|
| Marah | 0,73 | 0,89 | 0,80 | 1.076 |
| Jijik | 0,56 | 0,69 | 0,62 | 743 |
| Takut | 0,84 | 0,59 | 0,69 | 734 |
| Senang | 0,88 | 0,88 | 0,88 | 2.030 |
| Netral | 0,82 | 0,74 | 0,78 | 1.760 |
| Sedih | 0,81 | 0,77 | 0,79 | 1.767 |
| Terkejut | 0,91 | 0,95 | 0,93 | 1.512 |
| Rata-rata makro | 0,79 | 0,79 | 0,78 | 9.622 |
| Akurasi | | | 80,96% | 9.622 |

## 5.2.4 Keputusan emosi majemuk — penggabungan α = 0,45

τ_conf = 0,40; kombinasi yang memuat Netral dijadikan tunggal. Dataset tidak memiliki label majemuk, sehingga keputusan majemuk dinilai dari apakah dua emosi yang dilaporkan memuat label sebenarnya, bukan F1-score kombinasi emosi.

| τ | Tunggal | Majemuk | Tidak yakin | Akurasi keputusan tunggal | Majemuk memuat label benar | Top-1 benar saat majemuk |
|---|---|---|---|---|---|---|
| 0,10 | 76,9% | 3,7% | 19,3% | 91,10% | 92,42% | 60,21% |
| 0,15 | 74,0% | 6,7% | 19,3% | 91,87% | 91,00% | 65,15% |
| 0,20 | 70,8% | 9,9% | 19,3% | 92,66% | 90,42% | 68,31% |
| 0,25 | 67,1% | 13,6% | 19,3% | 93,22% | 90,73% | 72,09% |
| 0,30 | 63,3% | 17,4% | 19,3% | 93,65% | 91,15% | 75,18% |

Akurasi top-1 tanpa aturan keputusan: 80,77%. Bila akurasi keputusan tunggal lebih tinggi dari angka ini dan top-1 saat majemuk lebih rendah, berarti keputusan majemuk memang muncul pada kasus yang ambigu bagi model.

Pengaruh τ_conf (τ = 0,20):

| τ_conf | Tunggal | Majemuk | Tidak yakin | Akurasi keputusan tunggal |
|---|---|---|---|---|
| 0,30 | 77,7% | 18,0% | 4,4% | 88,77% |
| 0,40 | 70,8% | 9,9% | 19,3% | 92,66% |
| 0,50 | 59,5% | 2,6% | 37,9% | 96,62% |

Pasangan majemuk terbanyak (τ = 0,20):

| Pasangan | Jumlah | Porsi dari keputusan majemuk | Memuat label benar | Label sebenarnya |
|---|---|---|---|---|
| Marah-Senang | 194 | 20,2% | 99,5% | Senang 174, Marah 19, Netral 1 |
| Jijik-Sedih | 97 | 10,1% | 90,7% | Sedih 63, Jijik 25, Netral 5, Marah 2, Takut 1, Senang 1 |
| Jijik-Senang | 91 | 9,5% | 87,9% | Senang 70, Jijik 10, Netral 7, Sedih 3, Marah 1 |
| Takut-Sedih | 79 | 8,2% | 98,7% | Takut 47, Sedih 31, Netral 1 |
| Marah-Jijik | 71 | 7,4% | 90,1% | Marah 37, Jijik 27, Sedih 3, Takut 2, Senang 1, Netral 1 |
| Senang-Terkejut | 69 | 7,2% | 97,1% | Senang 34, Terkejut 33, Marah 1, Takut 1 |
| Marah-Terkejut | 64 | 6,7% | 85,9% | Terkejut 43, Marah 12, Takut 4, Senang 3, Jijik 2 |
| Marah-Takut | 49 | 5,1% | 95,9% | Takut 33, Marah 14, Senang 1, Sedih 1 |
| Takut-Senang | 49 | 5,1% | 93,9% | Senang 24, Takut 22, Marah 1, Jijik 1, Sedih 1 |
| Marah-Sedih | 42 | 4,4% | 83,3% | Marah 20, Sedih 15, Takut 3, Jijik 2, Senang 1, Netral 1 |

Gambar: `sapuan_tau.png`. Data lengkap: `sapuan_tau.csv`, `sapuan_tau_conf.csv`, `pasangan_majemuk.csv`.
