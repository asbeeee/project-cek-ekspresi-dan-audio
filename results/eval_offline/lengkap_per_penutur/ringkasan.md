# Ringkasan evaluasi luring — audio per penutur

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

## 5.2.2 Model suara (CNN-MFCC), data uji — audio per penutur

| Kelas | Precision | Recall | F1-score | Jumlah data |
|---|---|---|---|---|
| Marah | 0,55 | 0,76 | 0,64 | 243 |
| Jijik | 0,34 | 0,63 | 0,44 | 243 |
| Takut | 0,83 | 0,10 | 0,18 | 243 |
| Senang | 0,60 | 0,48 | 0,53 | 243 |
| Netral | 0,47 | 0,69 | 0,56 | 245 |
| Sedih | 0,62 | 0,23 | 0,33 | 243 |
| Terkejut | 0,39 | 0,40 | 0,40 | 47 |
| Rata-rata makro | 0,54 | 0,47 | 0,44 | 1.507 |
| Akurasi | | | 47,78% | 1.507 |

Gambar: `cm_audio_test.png`. Kelas dengan F1 terendah: Takut.

## 5.2.3 Penggabungan modalitas — audio per penutur

α dipilih pada **data validasi**: α = 0,55 (akurasi validasi 71,89%). Nilai α ini kemudian dipakai sekali pada data uji. Hasil adalah rata-rata 5 kali pemasangan acak (± simpangan baku).

| Konfigurasi | α | Akurasi uji | F1-score makro |
|---|---|---|---|
| Visual saja | 1,00 | 63,56% ± 0,00 | 0,59 |
| Audio saja | 0,00 | 47,20% ± 0,04 | 0,43 |
| Purwarupa (α tetap) | 0,50 | 69,60% ± 0,14 | 0,66 |
| Penggabungan, α dipilih pada validasi | 0,55 | 70,88% ± 0,17 | 0,67 |

Pasangan uji: 9.622 pasangan dari 1.507 sampel suara unik (setiap sampel suara dipakai rata-rata 6,4 kali).
Sebagai pembanding saja (jangan dilaporkan sebagai hasil): α terbaik bila dipilih langsung di data uji = 0,55 dengan akurasi 70,88%.

Gambar: `sapuan_alpha.png`, `cm_fusi_test.png`. Tabel per kelas: `laporan_fusi_test.csv`.

Per kelas pada α dipilih (pemasangan pertama, sehingga akurasinya bisa sedikit berbeda dari rata-rata):

| Kelas | Precision | Recall | F1-score | Jumlah data |
|---|---|---|---|---|
| Marah | 0,67 | 0,83 | 0,74 | 1.076 |
| Jijik | 0,40 | 0,60 | 0,48 | 743 |
| Takut | 0,82 | 0,38 | 0,52 | 734 |
| Senang | 0,87 | 0,86 | 0,87 | 2.030 |
| Netral | 0,62 | 0,79 | 0,70 | 1.760 |
| Sedih | 0,76 | 0,50 | 0,60 | 1.767 |
| Terkejut | 0,81 | 0,77 | 0,79 | 1.512 |
| Rata-rata makro | 0,71 | 0,68 | 0,67 | 9.622 |
| Akurasi | | | 70,74% | 9.622 |

## 5.2.4 Keputusan emosi majemuk — penggabungan α = 0,55

τ_conf = 0,40; kombinasi yang memuat Netral dijadikan tunggal. Dataset tidak memiliki label majemuk, sehingga keputusan majemuk dinilai dari apakah dua emosi yang dilaporkan memuat label sebenarnya, bukan F1-score kombinasi emosi.

| τ | Tunggal | Majemuk | Tidak yakin | Akurasi keputusan tunggal | Majemuk memuat label benar | Top-1 benar saat majemuk |
|---|---|---|---|---|---|---|
| 0,10 | 77,5% | 4,4% | 18,1% | 80,02% | 81,10% | 51,34% |
| 0,15 | 73,7% | 8,2% | 18,1% | 80,84% | 82,33% | 57,35% |
| 0,20 | 69,8% | 12,1% | 18,1% | 81,60% | 82,35% | 60,54% |
| 0,25 | 65,6% | 16,4% | 18,1% | 82,14% | 82,84% | 63,80% |
| 0,30 | 61,6% | 20,3% | 18,1% | 82,38% | 83,66% | 66,66% |

Akurasi top-1 tanpa aturan keputusan: 70,88%. Bila akurasi keputusan tunggal lebih tinggi dari angka ini dan top-1 saat majemuk lebih rendah, berarti keputusan majemuk memang muncul pada kasus yang ambigu bagi model.

Pengaruh τ_conf (τ = 0,20):

| τ_conf | Tunggal | Majemuk | Tidak yakin | Akurasi keputusan tunggal |
|---|---|---|---|---|
| 0,30 | 77,0% | 19,8% | 3,2% | 77,45% |
| 0,40 | 69,8% | 12,1% | 18,1% | 81,60% |
| 0,50 | 54,7% | 3,8% | 41,5% | 88,80% |

Pasangan majemuk terbanyak (τ = 0,20):

| Pasangan | Jumlah | Porsi dari keputusan majemuk | Memuat label benar | Label sebenarnya |
|---|---|---|---|---|
| Jijik-Sedih | 196 | 17,0% | 86,7% | Sedih 143, Jijik 27, Netral 10, Takut 9, Marah 3, Terkejut 3, Senang 1 |
| Marah-Terkejut | 154 | 13,3% | 89,0% | Terkejut 108, Marah 29, Takut 11, Jijik 3, Senang 3 |
| Jijik-Terkejut | 142 | 12,3% | 76,8% | Terkejut 84, Jijik 25, Takut 14, Sedih 10, Netral 5, Marah 3, Senang 1 |
| Marah-Senang | 131 | 11,4% | 82,4% | Senang 88, Marah 20, Takut 11, Terkejut 8, Jijik 3, Sedih 1 |
| Marah-Jijik | 122 | 10,6% | 69,7% | Marah 57, Jijik 28, Takut 14, Sedih 12, Terkejut 9, Senang 1, Netral 1 |
| Jijik-Senang | 81 | 7,0% | 77,8% | Senang 50, Jijik 13, Sedih 10, Netral 5, Takut 2, Terkejut 1 |
| Senang-Terkejut | 76 | 6,6% | 84,2% | Senang 34, Terkejut 30, Takut 12 |
| Marah-Sedih | 53 | 4,6% | 64,2% | Marah 27, Jijik 7, Sedih 7, Takut 4, Senang 4, Terkejut 3, Netral 1 |
| Jijik-Takut | 45 | 3,9% | 68,9% | Takut 30, Marah 6, Sedih 3, Terkejut 3, Netral 2, Jijik 1 |
| Marah-Takut | 38 | 3,3% | 94,7% | Takut 23, Marah 13, Terkejut 2 |

Gambar: `sapuan_tau.png`. Data lengkap: `sapuan_tau.csv`, `sapuan_tau_conf.csv`, `pasangan_majemuk.csv`.
