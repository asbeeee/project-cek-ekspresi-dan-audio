# Tabel 5.14 Hasil Pengujian Pengiriman Hasil Emosi ke Aplikasi Web

| Ukuran | Hasil | Keterangan |
|---|---|---|
| Jumlah kiriman | 3.933 kiriman | Sesi S8 (sekitar 30 menit) |
| Kiriman berhasil | 99,8% (3.924 dari 3.933) | Server membalas HTTP 2xx |
| Kiriman gagal atau ditolak | 9 kiriman | 9 gagal tersambung, 0 ditolak server |
| Waktu kirim rata-rata | 10,4 ms | Bolak-balik laptop ke server aplikasi |
| Waktu kirim persentil ke-95 | 25,9 ms | Maksimum 518,0 ms |
| Kesesuaian hasil pada aplikasi | isi manual: … dari … pengamatan sesuai | Dibandingkan dengan hasil pada laptop |
| Pemulihan setelah koneksi terputus | 1 kali terputus, pulih dalam 0,1 detik | Program tetap berjalan selama terputus |

Jenis kiriman: 190 hasil emosi, 403 tidak yakin, 3339 wajah tidak terdeteksi. Kiriman hanya dibuat saat hasil berubah atau secara berkala, jadi jumlahnya lebih kecil dari jumlah frame.
Waktu pulih dihitung sejak tombol m.
Per sesi: S8 P05: 3924/3933 berhasil.
PERHATIAN: 1 log tidak memakai kamera robot: P05 S8 (laptop). Sebutkan di laporan atau ulangi sesinya dengan kamera robot.
