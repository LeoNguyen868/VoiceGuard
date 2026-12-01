# Số liệu tham chiếu

EER (%), khoảng tin cậy 95% bootstrap 1000 lần trong ngoặc; thấp hơn là tốt hơn. Bảng chính dùng seed 2026; kết quả ba seed và kết quả trên nửa độc lập ở cuối tệp. Chấm trên GPU (RTX 5060). Độ chính xác số:
- FP32: mô hình gốc trên In-the-Wild ở window 4 s, và cả hai mô hình trên In-the-Wild ở kênh gốc với toàn bộ độ dài;
- FP16: các ô còn lại.

Chênh lệch FP16 so với FP32 đã đo trên In-the-Wild ở kênh gốc, window 4 s, là dưới 0.01 điểm. Khi tái lập bằng `reproduce.sh` (FP16), sai khác nhỏ do làm tròn là bình thường.

## In-the-Wild (31,779 đoạn)

**Window 4 s**

| Kênh | Mô hình gốc (24 lớp) | Bản 14 lớp | Chênh lệch |
|---|---|---|---|
| Gốc | 7.62 (7.35–7.90) | 6.89 (6.60–7.14) | -0.73 |
| G.711 μ-law | 9.44 (9.10–9.77) | 8.05 (7.77–8.34) | -1.39 |
| Băng hẹp 8 kHz | 9.41 (9.06–9.71) | 8.03 (7.74–8.30) | -1.38 |
| GSM 06.10 | 15.47 (15.11–15.88) | 10.98 (10.60–11.35) | -4.50 |
| AMR-NB | 13.29 (12.96–13.70) | 11.14 (10.77–11.45) | -2.15 |
| AMR-WB | 11.35 (11.03–11.68) | 8.83 (8.55–9.16) | -2.52 |
| G.722 | 7.78 (7.51–8.07) | 7.53 (7.24–7.79) | -0.25 |
| Opus 12 kbit/s | 14.56 (14.18–14.95) | 10.69 (10.32–11.04) | -3.87 |
| MP3 32 kbit/s | 7.50 (7.22–7.79) | 8.28 (7.95–8.56) | +0.78 |

**Toàn bộ độ dài**

| Kênh | Mô hình gốc (24 lớp) | Bản 14 lớp | Chênh lệch |
|---|---|---|---|
| Gốc | 5.42 (5.15–5.69) | 5.36 (5.09–5.64) | -0.06 |
| GSM 06.10 | 13.69 (13.33–14.08) | 10.76 (10.39–11.13) | -2.93 |
| AMR-NB | 11.82 (11.48–12.18) | 10.26 (9.93–10.61) | -1.55 |
| Opus 12 kbit/s | 13.30 (12.95–13.71) | 10.81 (10.44–11.16) | -2.50 |
| MP3 32 kbit/s | 5.98 (5.71–6.27) | 6.42 (6.09–6.67) | +0.45 |

## ASVspoof 5 dev (tập con 20,000 đoạn, seed 2026)

**Window 4 s**

| Kênh | Mô hình gốc (24 lớp) | Bản 14 lớp | Chênh lệch |
|---|---|---|---|
| Gốc | 1.33 (1.13–1.51) | 0.81 (0.67–1.01) | -0.52 |
| AMR-NB | 5.37 (4.97–5.78) | 2.09 (1.91–2.32) | -3.28 |
| Opus 12 kbit/s | 7.96 (7.44–8.44) | 1.71 (1.49–1.91) | -6.25 |

**Toàn bộ độ dài**

| Kênh | Mô hình gốc (24 lớp) | Bản 14 lớp | Chênh lệch |
|---|---|---|---|
| Gốc | 0.83 (0.67–1.03) | 0.36 (0.29–0.51) | -0.47 |
| AMR-NB | 3.53 (3.22–3.87) | 1.42 (1.24–1.64) | -2.11 |
| Opus 12 kbit/s | 5.29 (4.84–5.72) | 1.08 (0.94–1.30) | -4.21 |

Chênh lệch tính bằng điểm phần trăm (âm là bản 14 lớp tốt hơn). Khoảng tin cậy của chênh lệch dùng paired bootstrap: `python -m voiceguard.compare`.

## Bản 14 lớp với ba seed (In-the-Wild, window 4 s)

| Kênh | Mô hình gốc | Seed 2026 | Seed 2027 | Seed 2028 | Trung bình ± độ lệch chuẩn |
|---|---|---|---|---|---|
| Gốc 16 kHz | 7.62 | 6.89 | 6.85 | 6.45 | 6.73 ± 0.24 |
| Băng hẹp 8 kHz | 9.41 | 8.03 | 8.13 | 7.44 | 7.87 ± 0.38 |
| G.711 | 9.44 | 8.05 | 8.11 | 7.55 | 7.90 ± 0.31 |
| GSM | 15.47 | 10.98 | 10.92 | 11.43 | 11.11 ± 0.28 |
| Opus 12k | 14.56 | 10.69 | 10.58 | 11.27 | 10.85 ± 0.37 |
| MP3 32k | 7.50 | 8.28 | 8.29 | 8.02 | 8.20 ± 0.15 |
| AMR-NB | 13.29 | 11.14 | 11.08 | 11.24 | 11.15 ± 0.08 |
| AMR-WB | 11.35 | 8.83 | 8.79 | 9.37 | 9.00 ± 0.32 |
| G.722 | 7.78 | 7.53 | 7.45 | 6.96 | 7.31 ± 0.31 |

Cấu hình huấn luyện: `research/configs/train_control_L14_head.json`, chỉ đổi `--seed`.

## Nửa In-the-Wild không tham gia chọn lớp (window 4 s, 15.890 đoạn)

Danh sách đoạn: `research/splits/itw_eval_half.txt`. Chênh lệch EER (điểm) so với mô hình gốc, trong ngoặc là khoảng tin cậy 95% bootstrap ghép cặp 1000 lần. Tệp gốc: `research/results/evalhalf/`.

| Kênh | Mô hình gốc | Δ seed 2026 | Δ seed 2027 | Δ seed 2028 |
|---|---|---|---|---|
| Gốc 16 kHz | 7.53 | −0.66 (−1.09; −0.29) | −0.62 (−1.13; −0.28) | −1.00 (−1.44; −0.65) |
| Băng hẹp 8 kHz | 9.36 | −1.37 (−1.79; −0.98) | −1.39 (−1.83; −0.97) | −1.96 (−2.35; −1.54) |
| G.711 | 9.44 | −1.33 (−1.76; −0.95) | −1.42 (−1.85; −1.01) | −1.93 (−2.36; −1.52) |
| GSM | 15.03 | −4.26 (−4.89; −3.64) | −4.32 (−4.91; −3.73) | −3.76 (−4.40; −3.12) |
| Opus 12k | 14.46 | −3.69 (−4.28; −3.13) | −3.78 (−4.35; −3.25) | −3.10 (−3.68; −2.52) |
| MP3 32k | 7.40 | +0.71 (+0.35; +1.22) | +0.81 (+0.39; +1.27) | +0.36 (−0.03; +0.85) |
| AMR-NB | 13.22 | −2.18 (−2.73; −1.71) | −2.24 (−2.78; −1.79) | −2.18 (−2.72; −1.71) |
| AMR-WB | 11.38 | −2.58 (−3.05; −2.08) | −2.61 (−3.15; −2.13) | −2.07 (−2.61; −1.54) |
| G.722 | 7.67 | −0.07 (−0.48; +0.35) | −0.28 (−0.64; +0.18) | −0.69 (−1.05; −0.21) |

Lệnh: `research/scripts/fuse_scores.py --labels research/splits/itw_eval_half.txt --ref <kênh>_4s --combo L14=control_L14_head_<kênh>_4s --combo L14_s2027=control_L14_head_s2027_<kênh>_4s --combo L14_s2028=control_L14_head_s2028_<kênh>_4s`.
