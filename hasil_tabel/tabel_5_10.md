# Tabel 5.10 Hasil Pengukuran Waktu Respons dan Laju Pemrosesan

| Ukuran | Hasil | Target | Status |
|---|---|---|---|
| Waktu respons rata-rata | 48 ms | ≤ 300 ms | Tercapai |
| Waktu respons persentil ke-95 | 66 ms | ≤ 300 ms | Tercapai |
| Waktu respons maksimum | 1258 ms | – | – |
| Laju pemrosesan visual | 16,6 FPS | ≥ 30 FPS | Belum tercapai |
| Waktu inferensi model wajah per citra (luring) | 7,0 ms | – | – |
| Waktu ekstraksi MFCC dan inferensi model suara per potongan 3 detik (luring) | 7,0 ms | – | – |

Sumber waktu respons dan FPS: 1 log (S1), 5.427 frame; 100,0% frame bertanggapan ≤ 300 ms; median 53,7 ms.
FPS terendah antarsesi: 16,6 FPS. Laju aliran kamera robot sendiri sekitar 22 FPS, jadi FPS tidak bisa melebihi itu.
Luring diukur 2026-11-16 15:46 (GPU: NVIDIA GeForce RTX 4060 Laptop GPU); wajah n=200, p95 8,7 ms; suara n=200, p95 11,6 ms.
PERHATIAN: 1 log tidak memakai kamera robot: P03 S1 (laptop). Sebutkan di laporan atau ulangi sesinya dengan kamera robot.
