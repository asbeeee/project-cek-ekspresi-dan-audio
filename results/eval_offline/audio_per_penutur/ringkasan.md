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

## 5.2.4 Keputusan emosi majemuk — model wajah saja (data fusi tidak lengkap)

τ_conf = 0,40; kombinasi yang memuat Netral dijadikan tunggal. Dataset tidak memiliki label majemuk, sehingga keputusan majemuk dinilai dari apakah dua emosi yang dilaporkan memuat label sebenarnya, bukan F1-score kombinasi emosi.

| τ | Tunggal | Majemuk | Tidak yakin | Akurasi keputusan tunggal | Majemuk memuat label benar | Top-1 benar saat majemuk |
|---|---|---|---|---|---|---|
| 0,10 | 86,1% | 2,1% | 11,8% | 68,62% | 77,72% | 42,57% |
| 0,15 | 84,3% | 3,9% | 11,8% | 69,25% | 74,66% | 40,70% |
| 0,20 | 82,2% | 6,0% | 11,8% | 69,96% | 72,74% | 41,15% |
| 0,25 | 80,1% | 8,1% | 11,8% | 70,43% | 73,03% | 43,87% |
| 0,30 | 78,3% | 9,9% | 11,8% | 71,13% | 74,00% | 43,29% |

Akurasi top-1 tanpa aturan keputusan: 63,56%. Bila akurasi keputusan tunggal lebih tinggi dari angka ini dan top-1 saat majemuk lebih rendah, berarti keputusan majemuk memang muncul pada kasus yang ambigu bagi model.

Pengaruh τ_conf (τ = 0,20):

| τ_conf | Tunggal | Majemuk | Tidak yakin | Akurasi keputusan tunggal |
|---|---|---|---|---|
| 0,30 | 87,9% | 10,3% | 1,9% | 67,64% |
| 0,40 | 82,2% | 6,0% | 11,8% | 69,96% |
| 0,50 | 72,3% | 1,7% | 26,0% | 73,80% |

Pasangan majemuk terbanyak (τ = 0,20):

| Pasangan | Jumlah | Porsi dari keputusan majemuk | Memuat label benar | Label sebenarnya |
|---|---|---|---|---|
| Marah-Terkejut | 89 | 15,5% | 69,7% | Marah 36, Terkejut 26, Sedih 13, Takut 6, Jijik 5, Senang 3 |
| Takut-Sedih | 79 | 13,7% | 81,0% | Takut 32, Sedih 32, Netral 8, Marah 4, Senang 2, Terkejut 1 |
| Jijik-Sedih | 66 | 11,5% | 72,7% | Sedih 28, Jijik 20, Netral 13, Marah 3, Takut 1, Senang 1 |
| Takut-Terkejut | 63 | 10,9% | 82,5% | Takut 27, Terkejut 25, Marah 3, Senang 3, Sedih 3, Netral 2 |
| Marah-Sedih | 57 | 9,9% | 68,4% | Marah 22, Sedih 17, Takut 8, Jijik 4, Netral 4, Terkejut 2 |
| Senang-Terkejut | 48 | 8,3% | 72,9% | Terkejut 19, Senang 16, Netral 6, Marah 2, Takut 2, Sedih 2, Jijik 1 |
| Marah-Takut | 40 | 6,9% | 77,5% | Takut 17, Marah 14, Sedih 4, Terkejut 3, Jijik 1, Senang 1 |
| Marah-Jijik | 34 | 5,9% | 64,7% | Marah 11, Jijik 11, Sedih 6, Senang 3, Netral 2, Terkejut 1 |
| Sedih-Terkejut | 34 | 5,9% | 58,8% | Sedih 11, Terkejut 9, Marah 6, Netral 4, Jijik 2, Senang 2 |
| Senang-Sedih | 31 | 5,4% | 87,1% | Sedih 17, Senang 10, Terkejut 2, Jijik 1, Netral 1 |

Gambar: `sapuan_tau.png`. Data lengkap: `sapuan_tau.csv`, `sapuan_tau_conf.csv`, `pasangan_majemuk.csv`.
