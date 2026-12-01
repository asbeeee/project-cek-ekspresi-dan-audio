# Tabel 5.Xc Waktu Respons Gerakan Robot

| Subjek | Gerakan Dijalankan | Mulai Peragaan → Terdeteksi | Terdeteksi → Perintah | Perintah → Robot Bergerak | Terdeteksi → Robot Bergerak |
|---|---|---|---|---|---|
| P01 | 3 | 0,04 s | 1,58 s | 16 ms | 1,60 s |
| P02 | 2 | 0,00 s | 1,52 s | 18 ms | 1,54 s |
| P03 | 4 | 2,28 s | 1,51 s | 10 ms | 1,52 s |
| P04 | 2 | 0,00 s | 1,67 s | 6 ms | 1,67 s |
| Total | 11 | 0,84 s | 1,56 s | 12 ms | 1,57 s |

Rata-rata dari semua gerakan yang dijalankan robot (sesuai maupun salah).
Terdeteksi = awal rangkaian frame yang memicu gerakan (wajah terdeteksi, keputusan tunggal/majemuk, keyakinan >= batas, emosi sama). Terdeteksi → perintah memuat syarat emosi stabil 1,5 detik.
Perintah → robot bergerak = setengah dari waktu bolak-balik HTTP dikurangi lama gerakan di robot (perkiraan waktu kirim lewat LAN; jam laptop dan robot tidak disamakan).
Mulai peragaan → terdeteksi dihitung dari tombol emosi ditekan; 0 bila ekspresi sudah terdeteksi sebelum tombol ditekan.
PERHATIAN: 2 log tidak memakai kamera robot: P02 S9 (laptop), P02 S9 (laptop). Sebutkan di laporan atau ulangi sesinya dengan kamera robot.
PERHATIAN MIC: mikrofon hampir senyap saat peragaan pada P01 S9 (0%), P02 S9 (0%), P04 S9 (16%) (porsi frame bersuara). Hasil audio dan penggabungan sesi itu tidak mewakili model; periksa dengan cek_mic.py lalu ulangi sesinya.
