# Ringkasan pengujian real-time

1 sesi, 1 peserta, 365 frame. 1,0 detik pertama setelah label diganti tidak dihitung. Akurasi dihitung per frame terhadap label yang diperagakan; "percobaan" adalah satu kali peragaan emosi, dinilai benar bila hasil terbanyak selama peragaan sama dengan labelnya.

## Per sesi

| Sesi | Peserta | Kondisi | Durasi | FPS | Latensi rerata / p95 | Wajah terdeteksi | Akurasi fusi | Percobaan benar (top-1 / tampil) |
|---|---|---|---|---|---|---|---|---|
| S1 | P01 | 0,5 m, terang (620 lux) | 0,5 menit | 11,8 | 74 / 92 ms | 80,0% | - | 0 / 0 dari 0 |

## 5.2.5 Waktu respons dan laju pemrosesan (Tabel 5.10)

| Ukuran | Hasil | Target | Status |
|---|---|---|---|
| Latensi rata-rata (frame diterima → hasil tampil) | 74,0 ms | ≤ 300 ms | Tercapai |
| Latensi persentil ke-95 | 92,1 ms | ≤ 300 ms | Tercapai |
| Frame dengan latensi ≤ 300 ms | 99,7% | | |
| Latensi maksimum | 805,1 ms | | |
| Laju pemrosesan efektif | 11,8 FPS | ≥ 30 FPS | Belum tercapai |
| Laju pemrosesan terendah antar sesi | 11,8 FPS | | |

Latensi diukur di server sejak frame diterima sampai hasil ditampilkan; waktu kirim jaringan dari robot belum termasuk.

## 5.2.6 dan 5.2.7 Kondisi pengujian (Tabel 5.11–5.13)

| Kondisi | Sesi | Peserta | Frame | Wajah terdeteksi | Akurasi fusi | Akurasi visual | Akurasi audio | Akurasi tampil | Percobaan benar (top-1 / tampil) |
|---|---|---|---|---|---|---|---|---|---|
| 0,5 m, terang (620 lux) | S1 | 1 | 365 | 80,0% | - | - | - | - | 0 / 0 dari 0 |

Akurasi tampil menghitung apa yang benar-benar muncul di layar: keputusan majemuk dianggap salah dan "tidak yakin" dianggap Netral. Akurasi visual hanya dihitung pada frame yang wajahnya terdeteksi.

### Perbandingan terhadap kriteria (Tabel 5.14)

| Aspek | Sesi | Target | Hasil (akurasi fusi top-1) | Percobaan benar (top-1) | Status |
|---|---|---|---|---|---|
| Jarak dan pencahayaan: terang, 0,5 m | S1 | ≥ 85% | - | 0/0 | belum ada data |

Sesi dengan kebisingan sedang tidak dipakai untuk kriteria jarak dan pencahayaan.

## Keandalan operasi

Sesi terpanjang 0,5 menit (target ≥ 30 menit: Belum tercapai). Jeda antar frame terlama 0,81 s; 0 jeda lebih dari 1 detik; 0 kejadian koneksi terputus tercatat; 0 frame saat robot tidak terhubung.

## Emosi majemuk yang diperagakan (Tabel 5.9)

Kelas: Takut+Terkejut, Senang+Terkejut. Keputusan majemuk tepat pasangannya: 3,93%; minimal salah satu emosi benar: 35,39%; F1-score makro kombinasi emosi: 7,29% (target ≥ 60%: Belum tercapai).

| Emosi majemuk diperagakan | Jumlah percobaan | Keputusan majemuk tepat | Minimal satu emosi benar | F1-score |
|---|---|---|---|---|
| Takut+Terkejut | 1 | 7,9% | 70,8% | 0,15 |
| Senang+Terkejut | 1 | 0,0% | 0,0% | 0,00 |
| Rata-rata | 2 | 3,9% | 35,4% | 0,07 |

Label kebenaran di sini adalah emosi yang diminta untuk diperagakan, bukan hasil anotasi. F1 = 2·TP / (2·TP + FP + FN) per frame; FP dihitung dari frame peragaan emosi lain (tunggal maupun majemuk) yang diputuskan sebagai pasangan tersebut. Baris rata-rata adalah rerata antarkelas.
