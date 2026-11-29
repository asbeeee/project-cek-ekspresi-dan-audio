# Gerakan kepala robot sesuai emosi

Alur: `fusion_webcam.py --gesture_url` (laptop) → HTTP port 8093 → node
`emotion_gesture_node.py` (robot) → topic kepala `HeadState`.

Laptop mengirim satu emosi setiap kali emosi itu stabil sekitar 1,5 detik.
Robot menjalankan satu gerakan lalu kembali ke posisi awal.

| Emosi | Gerakan | Yang bergerak |
|---|---|---|
| Senang | menyapa (action group bawaan `greet`) | seluruh badan, gerakan bawaan robot |
| Sedih | menunduk dalam, tangan kanan maju ke depan | kepala + lengan kanan |
| Terkejut | dua tangan melebar ke depan, kepala mendongak | kepala + dua lengan |
| Takut | menunduk, dua tangan di depan dada, gemetar | kepala + dua lengan |
| Marah | tangan kanan lurus ke depan lalu menyapu keluar ke samping | kepala + lengan kanan |
| Jijik | kepala tersentak ke atas dan lengan sedikit mundur, lalu menunduk | kepala + dua lengan |
| Netral | diam | - |

Kaki tidak pernah digerakkan oleh gerakan buatan sendiri. Senang memakai action group bawaan
`greet` dari folder `ActionGroups` robot; lamanya dibaca node dari `greet.d6a` dan dicetak saat
node dijalankan. Action group bawaan tidak melewati batas servo di bawah, jadi jalankan robot di lantai. Kepala bergerak di rentang tilt -0,15..0,55 radian (tengah
0,30). Rentang 0,20–0,40 yang diuji tim Fazhri hanya sekitar ±6°, jadi anggukan nyaris
tidak terlihat; rentang baru masih di dalam rentang yang dipakai program contoh AiNex.
Lengan memakai nomor servo dari `cek_lengan.py` dan arah yang sudah dicek dengan
`cek_arah.py`. Siku robot ini menekuk ke belakang dan lengan atas tidak bisa diputar
(servo 17/18 tidak menjawab), jadi tangan tidak bisa menempel ke dada atau bersilang.
Semua bisa diubah di `ainex_emotion_gesture/config/gestures.yaml`; node menolak gerakan
yang keluar batas, terlalu cepat, menyentuh servo kaki, atau tidak kembali ke posisi awal.

Node ini terpisah dari bridge Fazhri (port 8091/8092) dan tidak mengubah kodenya.
Jangan jalankan dua sumber perintah kepala bersamaan (respons isyarat Fazhri,
face tracking, atau demo bawaan), karena perintahnya bisa saling menimpa.

IP di bawah memakai 192.168.50.10 (robot). Sesuaikan bila berubah.

## 1. Salin ke robot

Setiap kali `gestures.yaml` atau skrip di folder ini berubah, salin ulang.

PowerShell laptop, dari folder `Tugas Akhir`:

```powershell
scp -r robot/ainex_emotion_gesture ubuntu@192.168.50.10:/home/ubuntu/
```

## 2. Uji koneksi tanpa gerakan (dry-run)

Pakai token acak yang sama di robot dan laptop, minimal 16 karakter. Boleh sama
dengan token bridge Fazhri.

SSH robot (terminal yang ROS-nya aktif):

```bash
export AINEX_RESPONSE_TOKEN='GANTI_DENGAN_TOKEN_ACAK'
python3 /home/ubuntu/ainex_emotion_gesture/scripts/emotion_gesture_node.py
```

PowerShell laptop:

```powershell
$env:AINEX_RESPONSE_TOKEN='GANTI_DENGAN_TOKEN_ACAK'
$h = @{Authorization="Bearer $env:AINEX_RESPONSE_TOKEN"}
Invoke-RestMethod -Uri 'http://192.168.50.10:8093/status' -Headers $h
$body = @{event_id=[guid]::NewGuid().ToString(); emotion='happy'; confidence=0.9} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://192.168.50.10:8093/gesture' -Headers $h -ContentType 'application/json' -Body $body
```

Hasil yang benar: `status` menampilkan `dry_run: True`, lalu `dry_run_done`.
Terminal robot mencetak `DRY RUN Senang - menyapa (action group bawaan greet) ...`. Robot tidak bergerak.

Cara cepat mencoba ketujuh emosi sekaligus (tanpa kamera dan model):

```powershell
python robot\coba_7_emosi.py
```

Skrip mengirim Senang, Sedih, Terkejut, Takut, Marah, Jijik, lalu Netral satu per satu
dan mencetak jawaban robot. Netral seharusnya "robot diam (benar)".

Lalu coba dengan program utama:

```powershell
python fusion_webcam.py --camera_url "http://192.168.50.10:8080/stream?topic=/camera/image_raw&type=ros_compressed" --gesture_url http://192.168.50.10:8093
```

Overlay menampilkan `robot dry-run: siap` dan berubah menjadi `bergerak (...)`
saat emosi terkirim.

## 3. Kalibrasi sekali (robot ditopang, berdiri)

Matikan dulu node gerakan (Ctrl+C), face tracking, dan demo lain yang menggerakkan kepala.

**3a. Arah menunduk (wajib).** SSH robot:

```bash
rostopic pub -1 /head_tilt_controller/command ainex_interfaces/HeadState "{position: 0.20, duration: 1.0}"
rostopic pub -1 /head_tilt_controller/command ainex_interfaces/HeadState "{position: 0.30, duration: 1.0}"
```

Kalau pada 0.20 kepala **menunduk**, biarkan `arah: -1` di bagian `tilt`.
Kalau malah **mendongak**, ubah menjadi `arah: 1`.

**3b. Menoleh / pan (opsional, membuat Marah dan Jijik lebih jelas).**

```bash
rostopic list | grep -i head
```

Kalau ada `/head_pan_controller/command`, coba posisi kecil dulu dan selalu kembali ke tengah:

```bash
rostopic pub -1 /head_pan_controller/command ainex_interfaces/HeadState "{position: 0.0, duration: 1.0}"
rostopic pub -1 /head_pan_controller/command ainex_interfaces/HeadState "{position: 0.15, duration: 1.0}"
rostopic pub -1 /head_pan_controller/command ainex_interfaces/HeadState "{position: -0.15, duration: 1.0}"
rostopic pub -1 /head_pan_controller/command ainex_interfaces/HeadState "{position: 0.0, duration: 1.0}"
```

Catat posisi yang membuat kepala menghadap lurus (`tengah`) dan batas aman kiri/kanan
(`min`, `maks`, minimal ±0,25 dari tengah). Isi di bagian `pan`, lalu `aktif: true`.
Kalau topic pan tidak ada atau gerakannya aneh, biarkan `aktif: false`.

**3c.** Ubah `perangkat_sudah_dicek: true`, lalu salin ulang config dari laptop:

```powershell
scp robot/ainex_emotion_gesture/config/gestures.yaml ubuntu@192.168.50.10:/home/ubuntu/ainex_emotion_gesture/config/
```

## 4. Gerakan sungguhan (live)

SSH robot:

```bash
export AINEX_RESPONSE_TOKEN='GANTI_DENGAN_TOKEN_ACAK'
python3 /home/ubuntu/ainex_emotion_gesture/scripts/emotion_gesture_node.py _dry_run:=false
```

Tes satu per satu dari PowerShell (perintah `$body` di langkah 2), ganti
`emotion` dengan `happy`, `sad`, `surprise`, `fear`, `angry`, `disgust`. Tunggu
gerakan selesai sebelum tes berikutnya. Emosi yang gerakannya kurang pas bisa
dihapus dari `emosi_live` atau diubah langkahnya di `gestures.yaml`.

Status per gerakan di terminal robot lain:

```bash
rostopic echo /emotion_gesture/status
```

## 4b. Gerakan tangan: tes pertama dan merapikan

`servo.skala` di `gestures.yaml` mengatur seberapa jauh tangan bergerak (1.0 = penuh,
0.5 = setengah jalan). Setelah mengubah pose, coba dulu dengan 0.5 (robot dipegangi),
satu emosi per perintah:

```powershell
python robot\coba_7_emosi.py --emosi sad
python robot\coba_7_emosi.py --emosi surprise
python robot\coba_7_emosi.py --emosi fear
python robot\coba_7_emosi.py --emosi angry
```

Kalau arahnya sudah benar dan tidak ada yang membentur badan atau kepala, kembalikan
`skala: 1.0` lalu restart node.

Gerakan lengan dikirim langsung ke servo lewat `MotionManager` (cara yang sama dengan
contoh program bawaan AiNex), kepala tetap lewat topic `HeadState`.

**Merapikan pose** (mis. tangan kurang tinggi atau kurang ke tengah). Hentikan node, lalu:

```bash
python3 /home/ubuntu/ainex_emotion_gesture/scripts/atur_pose.py
```

Geser satu sendi per perintah (`r_el_yaw -40`, `r_sho_roll +20`, `cermin` untuk
menyalin ke lengan kiri). Setelah pas, `simpan sedih` mencetak baris
`sendi: {...}` yang tinggal ditempel ke langkah yang sesuai di `gestures.yaml`.
Sendi yang bisa digeser: `r_sho_pitch`/`l_sho_pitch` (maju-mundur),
`r_sho_roll`/`l_sho_roll` (membuka ke samping), `r_el_yaw`/`l_el_yaw` (siku).

## 5. Sesi uji per subjek (S9)

```powershell
python pengujian\tabel_subjek.py
```

Pilih "Jalankan sesi S9". Skrip menanyakan URL node gerakan (Enter =
`http://192.168.50.10:8093`) dan token bila `$env:AINEX_RESPONSE_TOKEN` belum diisi.
Tiap subjek memperagakan 7 emosi × 3 kali. Setelah semua subjek selesai, pilih
"Hitung" untuk dua tabel: hasil emosi per subjek dan respons gerakan robot per subjek.
Catat juga di lembar pengujian bila gerakan robot terlihat tidak sesuai.

## Keamanan

- Ctrl+C di laptop **bukan** tombol darurat. Gerakan yang sudah diterima robot tetap
  selesai. Pakai kendali daya robot bila perlu berhenti segera.
- Setelah satu error (mis. pengendali kepala tidak menjawab), node menolak semua
  gerakan sampai di-restart. Periksa penyebabnya dulu.
- Laptop berhenti mengirim 30 detik bila koneksi gagal, dan berhenti total bila robot
  melapor error.
- Status `command_sequence_done` berarti perintah selesai dikirim, bukan bukti posisi
  fisik. Gerakan tetap diamati langsung.

## Pemeriksaan tanpa robot

```powershell
python -m unittest discover -s robot/tests -v
```

Tes memakai ROS tiruan dan node dry-run lokal: isi `gestures.yaml`, aturan
keamanan node, aturan kirim di laptop, dan satu sesi S9 tiruan sampai tabelnya.
Tes tidak menguji mekanik robot, kamera, atau jaringan robot.
