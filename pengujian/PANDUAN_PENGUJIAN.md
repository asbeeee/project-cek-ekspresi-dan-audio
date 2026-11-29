# Panduan Pengujian

Skrip di folder ini menghasilkan angka, tabel, dan gambar untuk BAB V. Keempat berkas `.py` harus berada dalam satu folder karena saling memakai `common.py`.

| Berkas | Fungsi | Mengisi |
|---|---|---|
| `eval_offline.py` | Evaluasi luring pada data validasi dan uji | 5.2.1–5.2.4, ablasi untuk 5.2.7 |
| `session_logger.py` | Pencatat per frame, dipasang di server laptop | data untuk uji real-time |
| `analyze_session.py` | Mengolah log uji real-time (dipakai skrip tabel) | Tabel 5.9–5.13 dan Tabel 5.15 baris 3–7 dan 9 |
| `common.py` | Urutan kelas, aturan keputusan Persamaan (3.3), gaya grafik | – |

Pasang dependensi pada lingkungan Python yang sama dengan saat pelatihan:

```
pip install ultralytics torch librosa soundfile scikit-learn matplotlib opencv-python
```

---

## A. Evaluasi luring

### 1. Prediksi model wajah

Folder data wajah memakai struktur YOLO, yaitu `data/val/<kelas>/*.jpg` dan `data/test/<kelas>/*.jpg`. Nama folder kelas boleh `angry`, `anger`, `AN`, dan sejenisnya. Folder `contempt` otomatis dilewati.

```
python eval_offline.py predict-visual --model "E:\...\best.pt" --data "E:\...\dataset_wajah" --split val  --out pred_penutur\visual_val.csv
python eval_offline.py predict-visual --model "E:\...\best.pt" --data "E:\...\dataset_wajah" --split test --out pred_penutur\visual_test.csv
```

Citra diubah ke grayscale terlebih dahulu, sama seperti pada pipeline. Tambahkan `--no-grayscale` bila pelatihan memakai citra berwarna. Tambahkan `--device 0` bila ada GPU. Skrip juga mengukur waktu inferensi satu citra dan menyimpannya ke `visual_test.timing.json`.

### 2. Prediksi model suara

Ada tiga cara memberi data. Pilih salah satu.

- **Manifest CSV** (paling disarankan, terutama untuk pembagian per penutur): kolom `path,label,split,speaker`. Kolom `split` berisi `train`, `val`, atau `test`. Path boleh relatif terhadap letak CSV atau terhadap `--audio-root`.
- **Folder per kelas**: `--data "E:\...\suara"`, dengan struktur `suara/test/<kelas>/*.wav`.
- **MFCC yang sudah diekstrak**: `--features X_test.npy --labels y_test.npy`.

```
python eval_offline.py predict-audio --model "E:\...\best_audio_cnn_penutur.pt" --manifest split_penutur.csv --split val  --out pred_penutur\audio_val.csv
python eval_offline.py predict-audio --model "E:\...\best_audio_cnn_penutur.pt" --manifest split_penutur.csv --split test --out pred_penutur\audio_test.csv
```

Dua hal yang harus sama dengan skrip pelatihan:

- **Urutan kelas keluaran.** Bawaan skrip adalah `angry,disgust,fear,happy,neutral,sad,surprise`. Bila pelatihan memakai urutan lain (misalnya dari `LabelEncoder.classes_` atau dictionary sendiri), tulis urutan itu: `--audio-classes neutral,happy,sad,angry,fear,disgust,surprise`.
- **Normalisasi MFCC.** Tambahkan `--mfcc-norm` hanya bila pelatihan menormalkan MFCC per koefisien. Di `fusion.py` baris normalisasi dikomentari, jadi bawaannya tanpa normalisasi.

**Pemeriksaan cepat:** akurasi `audio_test` harus kembali mendekati 47,78% (per penutur) atau 64,19% (per berkas), dan `visual_test` mendekati 69,76%. Bila jauh berbeda, urutan kelas atau normalisasinya belum cocok.

### 3. Analisis

```
python eval_offline.py analyze --pred pred_penutur --out hasil_penutur --tag "audio per penutur"
python eval_offline.py analyze --pred pred_berkas  --out hasil_berkas  --tag "audio per berkas"
```

Untuk konfigurasi per berkas, jalankan langkah 2 dengan model dan manifest per berkas ke folder `pred_berkas`. Salin `visual_val.csv` dan `visual_test.csv` ke folder tersebut karena model wajahnya sama.

Isi folder hasil:

| Berkas | Dipakai di |
|---|---|
| `ringkasan.md` | semua tabel siap salin, dengan desimal koma |
| `laporan_visual_test.csv`, `cm_visual_test.png` | 5.2.1: tabel per kelas dan confusion matrix model wajah |
| `laporan_audio_test.csv`, `cm_audio_test.png` | 5.2.2: tabel per kelas dan confusion matrix model suara |
| `sapuan_alpha.csv`, `sapuan_alpha.png`, `cm_fusi_test.png` | 5.2.3: grafik sapuan α dan hasil penggabungan |
| `sapuan_tau.csv`, `sapuan_tau.png`, `sapuan_tau_conf.csv`, `pasangan_majemuk.csv` | 5.2.4: keputusan tunggal, majemuk, dan tidak yakin |
| baris "Visual saja" dan "Audio saja" di `ringkasan.md` | ablasi α = 1 dan α = 0 untuk 5.2.7 |

**Perbedaan dengan angka lama.** Nilai α sekarang dipilih pada data validasi, lalu dipakai sekali pada data uji. Pemasangan wajah–suara diulang lima kali dengan pengacakan berbeda, lalu dirata-ratakan. Hasilnya bisa sedikit berbeda dari 76,19% dan 83,84% yang dahulu dipilih langsung pada data uji. Angka baru inilah yang lebih kuat dipertahankan saat sidang. `ringkasan.md` tetap mencantumkan α terbaik pada data uji sebagai pembanding.

**Emosi majemuk.** Dataset tidak memiliki label majemuk, sehingga skrip tidak menghitung F1-score kombinasi emosi. Yang dilaporkan adalah porsi tiap jenis keputusan, akurasi keputusan tunggal, dan seberapa sering pasangan majemuk memuat label sebenarnya. Bila akurasi keputusan tunggal lebih tinggi daripada akurasi top-1 biasa, keputusan majemuk terbukti muncul pada kasus yang ambigu. F1-score kombinasi baru bisa diukur pada uji real-time dengan peragaan majemuk (bagian B).

---

## B. Pemasangan pencatat di server

**Sudah terpasang di `fusion_webcam.py` (14 November 2026)** - tidak perlu dipasang manual lagi. Pencatat menyala dengan `--log` atau otomatis bila `--peserta` diisi, log masuk ke `log_pengujian/` di root repo, tombol `a`/`z`/`t`/`g` dikunci selama mencatat, dan kejadian kamera putus/tersambung tercatat otomatis. Contoh satu sesi:

```
python fusion_webcam.py --camera_url "http://192.168.50.10:8080/stream?topic=/camera/image_raw&type=ros_compressed" --peserta P01 --sesi S1 --jarak 0.5 --cahaya terang --lux 620
python fusion_webcam.py --camera_url "http://192.168.50.10:8080/stream?topic=/camera/image_raw&type=ros_compressed" --peserta P01 --sesi S6 --jarak 1.0 --cahaya terang --mode visual
```

Bila `--web_url` dipakai, log pengiriman ke aplikasi HP ditulis sebagai `_kirim.csv`; `analyze_session.py` melewatinya.

Contoh di bawah ini adalah catatan pemasangan aslinya, memakai nama variabel dari `fusion_realtime.py` (nama lama).

```python
import argparse
from session_logger import SessionLogger, add_logger_args

def main():
    global ALPHA, TAU
    ap = argparse.ArgumentParser()
    add_logger_args(ap)                                   # --peserta --sesi --jarak --cahaya --lux --bising --snr --mode
    args = ap.parse_args()
    ALPHA = SessionLogger.mode_alpha(args.mode, ALPHA)    # --mode visual -> α = 1, --mode audio -> α = 0
    log = SessionLogger.from_args(args, alpha=ALPHA, tau=TAU, tau_conf=TAU_CONF)
    ...
    try:
        while True:
            frame = ...                                   # frame dari robot (atau cap.read())
            t_recv = log.now()                            # 1) catat waktu frame diterima
            face_box = detect_largest_face(face_detector, frame)
            visual_updated = False
            if face_box is not None:
                ...
                last_p_visual = results[0].probs.data.cpu().numpy()
                visual_updated = True
            ...
            p_final = decision_level_fusion(p_visual, p_audio, ALPHA)
            result = compound_emotion_decision(p_final, TAU, TAU_CONF)
            frame = draw_overlay(...)
            frame = log.draw_hud(frame)                   # 2) status REC dan label benar di pojok
            cv2.imshow('...', frame)
            log.log(t_recv, face_box, p_visual, p_audio, p_final, result, fps,      # 3) setelah imshow
                    alpha=ALPHA, tau=TAU, visual_updated=visual_updated,
                    connected=robot_terhubung, audio_source='robot', audio_level=worker.audio_level)
            key = cv2.waitKey(1) & 0xFF
            log.handle_key(key)                           # 4) tombol 0–7, h, j, k, l, m
            if key == ord('q'):
                break
            ...
    finally:
        log.close()                                       # 5) tutup berkas
```

Pada bagian WebSocket, catat kejadian koneksi agar uji KD-06 dan keandalan terekam otomatis:

```python
log.event('putus', 'klien robot terputus')      # saat koneksi lepas
log.event('tersambung', 'klien robot kembali')  # saat tersambung lagi
```

Catatan:

- Tombol `h`, `j`, `k`, `l`, `m`, `f`, dan `0`–`7` dipakai pencatat. Periksa agar tidak bentrok dengan tombol lain di `laptop_server.py`.
- Jangan mengubah α atau τ dengan tombol `a`/`z`/`t`/`g` di tengah sesi. Satu sesi harus satu konfigurasi.
- Log hanya berisi angka: tidak ada citra maupun suara yang disimpan. Hal ini sesuai dengan isi lembar persetujuan peserta.
- Latensi diukur dari frame diterima di laptop sampai hasil tampil, sesuai Tabel 2.2. Waktu kirim jaringan dari robot belum termasuk.

Contoh menjalankan satu sesi:

```
python laptop_server.py --peserta P01 --sesi S1 --jarak 0.5 --cahaya terang --lux 620
python laptop_server.py --peserta P01 --sesi S6 --jarak 1.0 --cahaya terang --mode visual
```

Saat peserta mulai memperagakan, operator menekan tombol emosinya (misalnya `4` untuk Senang). Tekan `0` saat jeda.

**Panel skor langsung (pojok kanan atas, tombol `f` untuk menyembunyikan).** Selama pencatatan, layar menampilkan skor sesi yang sedang berjalan:

- akurasi top-1 fusi pada peragaan emosi tunggal;
- untuk tiap emosi majemuk yang sudah diperagakan (tombol `h`/`j`/`k`/`l`): jumlah frame, porsi keputusan majemuk yang tepat, porsi keluaran yang memuat minimal satu emosi benar (`>=1`), dan F1-score;
- F1-score rata-rata (makro) dari emosi majemuk tersebut.

F1-score dihitung per frame. Untuk Senang+Terkejut, misalnya: TP adalah frame saat peserta memperagakan Senang+Terkejut dan sistem memutuskan majemuk Senang+Terkejut; FN adalah frame peragaan Senang+Terkejut dengan keluaran lain (tunggal, pasangan lain, atau tidak yakin); FP adalah frame peragaan emosi lain, tunggal maupun majemuk, yang diputuskan sebagai Senang+Terkejut. F1 = 2·TP / (2·TP + FP + FN). Karena FP ikut dihitung dari peragaan emosi tunggal, sesi S1 yang berisi peragaan tunggal dan majemuk memberi F1 yang paling bermakna.

Frame tanpa label dan `--settle` detik pertama setelah label diganti (bawaan 1 detik) tidak dihitung, sama dengan `analyze_session.py`. Panel ini hanya untuk memantau jalannya sesi; angka untuk laporan diambil dari `analyze_session.py` karena skrip itu menggabungkan semua sesi dan peserta. Ringkasan panel juga dicetak di terminal saat program ditutup.

---

## C. Analisis uji real-time

```
python analyze_session.py log_pengujian --out hasil_realtime
```

`--settle 1.0` (bawaan) membuang 1 detik pertama setelah label diganti. Penyangga audio berdurasi 3 detik, jadi untuk sesi `--mode audio` sebaiknya pakai `--settle 2`.

| Berkas | Dipakai di |
|---|---|
| `ringkasan_realtime.md` | semua tabel siap salin |
| tabel "5.2.5" | waktu respons dan FPS, termasuk status terhadap target 300 ms dan 20 FPS |
| tabel "5.2.6 dan 5.2.7" dan "Perbandingan terhadap kriteria" | jarak, pencahayaan, kebisingan, satu modalitas, beserta status terhadap target |
| bagian "Keandalan operasi" | Tabel 5.15 baris 9 |
| bagian "Emosi majemuk yang diperagakan" | Tabel 5.9 (siap salin, termasuk baris rata-rata) dan Tabel 5.15 baris 3 |
| tabel "Per emosi" | jumlah percobaan benar untuk PW-03..09 (kolom visual) dan PS-03..09 (kolom audio) |
| `cm_realtime.png` | confusion matrix uji real-time |

---

## C2. Skrip per tabel (cara paling mudah)

Setiap tabel hasil real-time punya skrip sendiri di folder `pengujian/`. Jalankan dari root repo, misalnya `python pengujian\tabel_5_9.py`, atau buka berkasnya di VS Code lalu tekan Run. Tanpa argumen, skrip menampilkan menu: jalankan sesi (fusion_webcam.py otomatis diberi `--sesi`, `--jarak`, `--cahaya`, `--mode`, dan `--settle` yang benar; sumber kamera, kode peserta, lux, dan SNR ditanyakan), hitung isi tabel, atau latihan (log masuk ke `log_coba/` dan tidak ikut dihitung).

**Cek mikrofon dulu.** Pada pengujian 16 November, mikrofon tidak menangkap suara sama sekali di S1 dan S6, dan hanya sesekali di S2, S5, dan S7, sehingga model suara terus menebak "Takut" dan hasil penggabungan ikut turun. Sebelum sesi yang memakai audio, jalankan `python pengujian\cek_mic.py`: skrip menampilkan daftar mikrofon, merekam 6 detik sambil kamu mengucapkan satu kalimat, menilai apakah ucapan tertangkap, dan menampilkan tebakan model suara. Mikrofon yang lolos bisa disimpan; skrip tabel lalu otomatis memberi `--mic <nomor>` ke fusion_webcam.py. Selama sesi, kotak merah "MIC SENYAP" muncul bila mikrofon tidak menangkap suara lebih dari 5 detik, dan hasil hitung tabel mencetak "PERHATIAN MIC" untuk sesi yang mikrofonnya hampir senyap saat peragaan (kurang dari 20% frame berlabel bersuara).

**Pengiriman ke aplikasi web.** Saat menjalankan sesi, skrip menanyakan URL server aplikasi Fazhri (Enter = tidak dikirim), room, dan API key. Bila diisi, fusion_webcam.py dijalankan dengan `--web_url` dan setiap kiriman dicatat di `_kirim.csv` (status HTTP dan waktu bolak-balik). Yang diuji hanya sisi pengirim di laptop; tampilan aplikasi adalah bagian Fazhri. Untuk Tabel 5.14, jalankan S8 dengan pengiriman aktif, putuskan koneksi sekitar 5 detik di tengah sesi lalu tekan `m` saat tersambung kembali, dan bila memungkinkan cocokkan hasil di HP dengan di laptop pada sekitar 20 pergantian emosi. Log yang punya `_kirim.csv` ditandai `[app]` di menu.

**Sumber kamera.** Setiap kali menjalankan sesi, pilih kamera robot (aliran MJPEG dari 192.168.50.10) atau webcam laptop. Pilihan terakhir menjadi bawaan berikutnya. Sumber kamera tercatat di `_meta.json`; log dari webcam laptop diberi tanda `[laptop]` di menu, dan hasil hitung mencetak baris PERHATIAN bila ada log yang tidak memakai kamera robot, karena rancangan pengujian (Tabel 5.1) memakai kamera robot.

| Skrip | Sesi yang dijalankan | Mengisi |
|---|---|---|
| `tabel_5_9.py` | S1 | Tabel 5.9 emosi majemuk (S1 juga dipakai Tabel 5.11) |
| `tabel_5_10.py` | - (memakai semua log) + `ukur-luring` | Tabel 5.10 waktu respons, FPS, dan waktu inferensi luring (ukur-luring tidak perlu robot) |
| `tabel_5_11.py` | S1, S2, S3, S4 | Tabel 5.11 jarak dan pencahayaan |
| `tabel_5_12.py` | S2, S5 | Tabel 5.12 kebisingan (S2 juga dipakai Tabel 5.11) |
| `tabel_5_13.py` | S6, S7 | Tabel 5.13 visual saja dan audio saja |
| `tabel_5_14.py` | S8 (dengan pengiriman ke aplikasi) | Tabel 5.14 pengiriman hasil emosi ke aplikasi web: keberhasilan kiriman, waktu kirim, pemulihan setelah koneksi diputus |
| `tabel_5_15.py` | S8 (sama) | Tabel 5.15 baris 3–11, termasuk keandalan 30 menit |
| `tabel_subjek.py` | S9 (dengan gerakan robot) + `hitung_lama` | Tabel uji emosi per subjek (emosi × subjek) dan respons gerakan robot per subjek; `hitung_lama` membuat tabel per subjek dari log S1–S5 yang sudah ada |

Setiap sesi cukup dijalankan sekali per peserta; menu menampilkan peserta yang sudah punya log untuk tiap sesi. Hasil hitung dicetak di terminal dan disimpan ke `hasil_tabel/tabel_5_X.md` dan `.csv`. Contoh tanpa menu:

```
python pengujian\tabel_5_9.py jalankan --peserta P01 --lux 620
python pengujian\tabel_5_9.py jalankan --peserta P01 --kamera laptop     (webcam laptop)
python pengujian\tabel_5_11.py jalankan S3 --peserta P01 --lux 320
python pengujian\tabel_5_12.py jalankan S5 --peserta P01 --snr 15
python pengujian\tabel_5_10.py ukur-luring
python pengujian\tabel_5_9.py hitung
```

Argumen yang tidak dikenal skrip diteruskan ke fusion_webcam.py, misalnya `--min_face 60` atau `--web_url ...`.

**Uji per subjek dan gerakan robot (S9).** Permintaan pembimbing: tunjukkan hasil tiap orang yang benar-benar diuji per emosi, bukan hanya angka gabungan. Di sesi S9 tiap subjek memperagakan 7 emosi × 3 kali (terang, 1,0 m, tenang) sementara robot menggerakkan kepala satu kali untuk tiap emosi yang dikenali stabil sekitar 1,5 detik; saat Netral robot seharusnya diam. Siapkan node gerakan di robot dulu (`robot/README_GERAK.md`), lalu `python pengujian\tabel_subjek.py` → jalankan S9. Skrip menanyakan URL node gerakan dan token (token diteruskan lewat variabel lingkungan, tidak tercetak). Tekan `0` di antara percobaan dan tunggu robot selesai bergerak. Hitung menghasilkan `hasil_tabel/tabel_subjek.md` (isi sel = percobaan benar/jumlah percobaan), `tabel_subjek_robot.md` (respons robot sesuai, gerakan salah, robot diam, waktu sampai gerak), dan `tabel_subjek_percobaan.csv` (rincian tiap percobaan untuk lampiran). Percobaan dihitung benar dengan aturan yang sama seperti kolom percobaan di analyze_session.py. Nomor tabel diisi di konstanta `NOMOR` pada skrip.

```
python pengujian\tabel_subjek.py jalankan --peserta P01 --lux 620
python pengujian\tabel_subjek.py jalankan --peserta P01 --tanpa_gerak      (tanpa robot)
python pengujian\tabel_subjek.py hitung
python pengujian\tabel_subjek.py hitung_lama                               (dari log S1–S5)
```

---

## C3. Skrip pendukung laporan

Ketiga skrip ini membaca log yang sama dengan skrip tabel dan menulis berkas Word ke `hasil_laporan/`. Laporan tidak diubah; bagian berstabilo kuning diisi atau diperiksa manual sebelum disalin.

| Skrip | Keluaran | Untuk |
|---|---|---|
| `draf_paragraf.py` | `draf_paragraf.docx` | Kalimat 5.1.1, paragraf setelah Tabel 5.9–5.14, Tabel 5.16 baris 6, Simpulan 6.1 butir b–d, dan Abstrak (Indonesia dan Inggris) dengan angka dari log |
| `lampiran_d.py` | `Lampiran_D_Data_Pengujian.docx` | Tabel D.1–D.5 (kondisi dan hasil per sesi, per emosi, emosi majemuk per peserta, pengiriman ke aplikasi) dan Gambar D.1 confusion matrix real-time |
| `lampiran_ab.py` | `Lampiran_A_B_Program.docx` | Potongan program inti untuk Lampiran A (laptop) dan Lampiran B (pelatihan), diambil langsung dari kode beserta nomor barisnya |

```
python pengujian\draf_paragraf.py
python pengujian\lampiran_d.py
python pengujian\lampiran_ab.py
```

`draf_paragraf.py` memakai `hasil_tabel/waktu_luring.json`, jadi jalankan `tabel_5_10.py ukur-luring` dulu agar kalimat 5.2.5 lengkap. Kedua skrip pertama juga menerima `--coba` untuk mencoba dari `log_coba/`.

**Tangkapan layar (Subbab 4.2.6 dan Lampiran C).** Saat `fusion_webcam.py` berjalan, tekan `s` untuk menyimpan tampilan saat itu (kotak wajah, panel probabilitas, keputusan) ke folder `tangkapan/`. Bila pencatat aktif, nama berkasnya ikut dicatat di `_kejadian.csv`. Lembar persetujuan menyatakan citra peserta tidak disimpan, jadi gunakan wajah sendiri atau peserta yang sudah setuju. Folder `tangkapan/` dan `log_coba/` sudah dimasukkan ke `.gitignore` supaya tidak ikut terunggah.

---

## D. Lembar pengujian

`Lembar_Pengujian_Hasbi.docx` berisi lembar penjelasan dan persetujuan peserta, rencana sesi S1–S8, lembar pencatatan per sesi, dan lembar uji keandalan. Cetak lembar persetujuan rangkap dua untuk setiap peserta dan satu lembar pencatatan untuk setiap sesi. Setelah diisi, lembar tersebut dapat dipindai untuk Lampiran D.
