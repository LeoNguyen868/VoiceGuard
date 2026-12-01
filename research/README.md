# Mã nghiên cứu

Thư mục này là bản chụp mã nghiên cứu dùng để tạo các số liệu trong báo cáo đồ án: huấn luyện, đánh giá, đo chi phí, phân tích theo lớp và kiểm thử. Dịch vụ phát hành nằm ở thư mục gốc của kho mã; gói `voiceguard/` trong thư mục này là phiên bản dùng trong thực nghiệm và được giữ nguyên để các script nhập đúng mã đã tạo số liệu.

Bản chụp không gồm dữ liệu âm thanh, file score, cache, checkpoint và thư mục `results/`. Các script ghi kết quả vào `results/` (score ở `results/scores/<tag>.txt`, chỉ số ở `results/<tag>.json`) và ghi ngưỡng theo kênh vào `calibration/`.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `voiceguard/` | Mô hình, mô phỏng kênh thoại, chỉ số, chính sách ngưỡng, API dùng trong thực nghiệm |
| `scripts/` | Script huấn luyện, đánh giá, đo chi phí và phân tích |
| `tests/` | Unit test và API test |
| `calibration/` | Ngưỡng theo kênh của từng mô hình, do `scripts/criteria.py` và `scripts/summarize.py` tạo ra |
| `configs/` | Cấu hình huấn luyện đầy đủ của bản 14 lớp và bản 24 lớp đối chứng (ba seed) |

## Cài đặt

```bash
cd research
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # hoặc .../whl/cpu
pip install -r requirements.txt
```

Bước so sánh tương đương với mã gốc (`verify_parity.py`) cần thêm fairseq và mã Nes2Net của tác giả, giữ `numpy<2`.

Ký hiệu đường dẫn trong các lệnh dưới đây:
- `<ITW>`, `<ITW_LABELS>`: thư mục In-the-Wild và file nhãn (`<tên> bonafide|spoof`);
- `<LA>`: thư mục ASVspoof 2019 LA; `<ASV5>`, `<ASV5_LABELS>`: tập dev của ASVspoof 5 và file nhãn;
- `<SEA>`: phần tiếng Việt của SEA-Spoof do `scripts/prep_seaspoof_vi.py` tạo ra;
- `<NES2NET>`: mã gốc Nes2Net của tác giả; `<CACHE>`: thư mục cache âm thanh đã qua kênh của `eval_itw.py`;
- `<kênh>`: một trong `none nb8k g711u gsm amrnb amrwb g722 opus12 mp3_32`.

## Mô hình triển khai và cấu hình huấn luyện

Mô hình triển khai là bản 14 lớp `control_L14_head`: encoder XLS-R của checkpoint In-the-Wild của tác giả được cắt còn 14 lớp Transformer và đóng băng cùng các lớp BatchNorm, chỉ classifier Nes2Net-X được huấn luyện lại trên ASVspoof 2019 LA. Cấu hình đầy đủ nằm trong `configs/train_control_L14_head.json`, mục `args`:

```bash
python scripts/convert_checkpoint.py --src <NES2NET>/WavLM_Nes2Net_X_ITW.pt --dst ckpt/nes2netx_itw_vg.pt
python scripts/train.py --init ckpt/nes2netx_itw_vg.pt --la_root <LA> --nes2net <NES2NET> \
    --tag control_L14_head --codec_p 0 --num_layers 14 --freeze_encoder --freeze_bn \
    --lr 1e-6 --lr_head 1e-4 --weight_decay 1e-4 --epochs 6 --patience 2 --select last \
    --batch_size 4 --accum 4 --amp bf16 --rawboost 1 --dev_subset 4000 --seed 2026
```

Bản 24 lớp đối chứng (D5, `control_L24_head`) dùng cùng cấu hình với `--num_layers 0` (giữ đủ 24 lớp) và `--grad_ckpt`, với ba seed 2026, 2027 và 2028 (`configs/train_control_L24_head*.json`).

Tiền tố `control` trong tên mô hình và trong trường `source` của các file ngưỡng (`configs/policy/` ở thư mục gốc) nghĩa là mô hình được huấn luyện không có codec augmentation (`--codec_p 0`). Các biến thể có codec augmentation (`--codec_p` > 0, tiền tố `codecaug`, dùng tập codec `TRAIN_POOL` trong `voiceguard/channel.py`) đã được thử nghiệm và cho EER trên In-the-Wild kém hơn bản đối chứng; mô hình triển khai không dùng codec augmentation.

## Ánh xạ bảng, hình của báo cáo tới lệnh tạo số liệu

Số bảng và hình theo bản báo cáo nộp kèm. Các lệnh `eval_itw.py` và `eval_shared.py` ghi file score; các lệnh còn lại đọc file score đã có.

| Bảng, hình | Nội dung | Script và lệnh |
|---|---|---|
| Bảng 2.3 | Tái lập EER của Nes2Net-X trên In-the-Wild, toàn bộ độ dài | `eval_itw.py --ckpt ckpt/nes2netx_itw_vg.pt --data_dir <ITW> --labels <ITW_LABELS> --channel none --duration full --tag clean_full` (bước E2 của `scripts/run_gpu_all.sh`) |
| Hình 2.1 | Độ trễ của encoder và classifier trên CPU theo độ dài đoạn | `bench_compute.py --device cpu --threads 4 --durations 1 2 4 8 --out results/bench_cpu.json` |
| Bảng 2.4 | Phân bổ độ trễ giữa encoder và classifier theo phần cứng, batch 1 | `bench_compute.py` trên CPU như trên và trên GPU: `--device cuda --precisions fp32 fp16 --out results/bench_gpu.json` |
| Hình 2.2 | EER của mô hình gốc qua các kênh thoại, window 4 s | `eval_itw.py ... --channel <kênh> --duration 4 --tag <kênh>_4s` (bước E3), tổng hợp bằng `summarize.py --results results --labels <ITW_LABELS>` |
| Hình 2.3 | EER theo lượng âm thanh đầu đoạn, chia theo độ dài gốc của đoạn | `eval_itw.py ... --channel none --duration <d> --tag clean_<d>s` với d = 1, 2, 3, 6 (bước E4); chia theo độ dài: `duration_breakdown.py --data_dir <ITW> --labels <ITW_LABELS>` |
| Bảng 3.4 | Các biến thể huấn luyện | `train.py` với cấu hình trong `configs/`; chấm bằng `eval_itw.py` trên 9 kênh và so với mô hình gốc bằng `paired_delta.py --labels <ITW_LABELS> --model <tiền tố>` |
| Bảng 4.2 | Mô hình gốc trên fairseq so với mô hình trên transformers | `verify_parity.py --nes2net_dir <NES2NET> --xlsr <NES2NET>/xlsr2_300m.pt --orig_ckpt <NES2NET>/WavLM_Nes2Net_X_ITW.pt --vg_ckpt ckpt/nes2netx_itw_vg.pt --data_dir <ITW> --n 200` (bước E1) |
| Hình 4.1 | Probe tuyến tính theo từng lớp của encoder | `layer_stats.py --ckpt ckpt/nes2netx_itw_vg.pt --la_root <LA> --split train --out feats/la_train_none` và `layer_stats.py --ckpt ckpt/nes2netx_itw_vg.pt --cache <CACHE>/<tập>_<kênh>_4s.npy --out feats/<tập>_<kênh>` cho từng tập kiểm tra; sau đó `layer_probe.py --train feats/la_train_none --test feats/itw_none feats/itw_opus12 ... --labels <ITW_LABELS> <SEA>/labels.txt --out results/probe_la_raw` |
| Hình 4.2, Bảng 4.3 | EER của ba mô hình qua chín kênh; bản 24 lớp và bản 14 lớp với ba seed | `eval_itw.py --ckpt ckpt/control_L14_head.pt ... --channel <kênh> --duration 4 --cache_dir <CACHE> --tag control_L14_head_<kênh>_4s`; chênh lệch so với mô hình gốc: `paired_delta.py --labels <ITW_LABELS> --model control_L14_head --meta <ITW>/meta.csv` (lặp với `control_L14_head_s2027`, `_s2028` cho các seed khác); cấu hình: `configs/train_control_L14_head*.json`, `configs/train_control_L24_head*.json`; kết quả của seed 2027, 2028: `results/seeds_L14/` |
| Bảng 4.4 | EER trên In-the-Wild theo kênh, toàn bộ độ dài | `eval_shared.py --ckpt ckpt/nes2netx_itw_vg.pt --ckpt_trunc ckpt/control_L14_head.pt --data_dir <ITW> --labels <ITW_LABELS> --channel <kênh> --durations full --fp16 --prefix "" --prefix_trunc control_L14_head_`; so sánh: `fuse_scores.py --labels <ITW_LABELS> --ref <kênh>_full --combo L14=control_L14_head_<kênh>_full --out results/cmp_full_L14_<kênh>` |
| Bảng 4.5 | EER trên nửa In-the-Wild không tham gia chọn lớp, window 4 s, ba seed | Danh sách đoạn: `splits/itw_eval_half.txt`; `fuse_scores.py --labels splits/itw_eval_half.txt --ref <kênh>_4s --combo D5=control_L24_head_<kênh>_4s --combo L14=control_L14_head_<kênh>_4s --combo L14_s2027=control_L14_head_s2027_<kênh>_4s --combo L14_s2028=control_L14_head_s2028_<kênh>_4s --out results/cmp_evalhalf_4s_<kênh>`; kết quả: `results/evalhalf/` |
| Bảng 4.6 | EER trên ASVspoof 5 dev, tập con 20.000 đoạn | `eval_shared.py ... --data_dir <ASV5> --labels <ASV5_LABELS> --channel <kênh> --durations full 4 --subset 20000 --seed 2026 --fp16 --prefix asv5dev_base_ --prefix_trunc asv5dev_control_L14_head_`; so sánh bằng `fuse_scores.py --ref asv5dev_base_<kênh>_4s`; kiểm tra dấu hiệu tắt: `shortcut_cues.py --data_dir <ASV5> --labels <ASV5_LABELS>` |
| Hình 4.3 | Chênh lệch EER theo số lớp Transformer giữ lại | `train.py` với cấu hình của bản 14 lớp, thay `--num_layers` bằng 12, 14, 16, 18, 20, 22 và `--num_layers 0` cho 24 lớp, tag `control_L<K>_head`; chấm bằng `eval_itw.py` trên In-the-Wild, ASVspoof 5 dev và SEA-Spoof; chênh lệch so với mô hình gốc bằng `fuse_scores.py --ref <tag mô hình gốc> --combo L<K>=<tag control_L<K>_head>` |
| Bảng 4.7, Bảng 4.8 | EER trên phần tiếng Việt của SEA-Spoof; theo nguồn giọng thật | Chuẩn bị dữ liệu: `prep_seaspoof_vi.py --raw <thư mục tải> --out <SEA>`; chấm: `eval_itw.py --ckpt <ckpt> --data_dir <SEA>/flac --labels <SEA>/labels.txt --channel <kênh> --duration 4 --tag seavi_raw_<mô hình>_<kênh>_4s`; theo nguồn giọng thật và hệ thống tạo giọng: `bona_source.py --groups results/seavi_bona_groups.tsv --systems <SEA>/systems.txt --tags ...`, `eer_by_system.py --systems <SEA>/systems.txt --data_dir <SEA>/flac --tags ...`; dấu hiệu tắt: `shortcut_cues.py`, `normalize_clips.py` |
| Bảng 4.9 | Chi phí theo số lớp Transformer | `bench_compute.py --num_layers 14 --device cpu --precisions fp32 --durations 4 --batch_sizes 1 --out results/bench_L14_cpu.json`, `--device cuda --precisions fp32 fp16 --batch_sizes 1 4 8 16 32 --out results/bench_L14_gpu.json`; tương tự với `--num_layers 12` và 24 lớp |
| Hình 4.4 | Độ trễ p95 theo số cuộc gọi đồng thời | Trong tiến trình: `VG_CKPT=<ckpt> VG_DEVICE=cuda VG_FP16=1 VG_CUDA_GRAPH=1 python scripts/load_test.py --calls 25 50 100 150 200 250 300 --tag gpu_fp16_graph_batch`; không gom batch: thêm `VG_BATCH=0`; qua mạng: `load_test.py --url http://127.0.0.1:8000 --calls 8 16 32 64 96 128 --seconds 30 --p95_target_ms 500 --stop_after_fail --tag L14_fp16` |
| Bảng 4.10 | FRR và FAR tại ngưỡng EER và ngưỡng mức cao | `summarize.py --results results --labels <ITW_LABELS>` (bước E7): ngưỡng tính trên một nửa phân tầng, tỷ lệ đo trên nửa còn lại |
| Bảng 4.11 | FAR tại t_tb và mức đạt tiêu chí A2 theo kênh | `criteria.py --labels <ITW_LABELS> --model <tên> --prefix <tiền tố score>`, ví dụ `--model L14 --prefix control_L14_head_` và `--model baseline --prefix ""` |
| Bảng 4.12 | Tiêu chí A1, A2, A3, L1 và C1 | `criteria.py ... --loadtest results/loadtest_<tag>.json --capacity_target 100`; lệnh này cũng ghi `calibration/<mô hình>_<kênh>_4s.json`, nguồn của các file ngưỡng phát hành trong `configs/policy/` |
| Bảng 4.13 | Unit test | `python tests/test_pipeline.py` và `python tests/test_training.py` (mô hình thu nhỏ, trọng số ngẫu nhiên; `VG_TEST_FULL=1` dùng kiến trúc XLS-R 300M đầy đủ) |
| Bảng 4.14 | API test | `python tests/test_api.py` |
| Bảng 4.15 | Test dịch vụ | `python -m unittest discover -s tests -v` ở gốc kho (thư mục `tests/` của sản phẩm) |

Toàn bộ chương 2 (bước E0 đến E7) chạy được bằng một lệnh trên máy có GPU: `NES2NET=<NES2NET> ITW_DIR=<ITW> ITW_LABELS=<ITW_LABELS> bash scripts/run_gpu_all.sh`.

Các script còn lại phục vụ những hướng đã thử và không đưa vào mô hình triển khai: `distill.py` (chưng cất vào encoder rút gọn), `adabn.py` (thích nghi BatchNorm), `wiseft.py` (trung bình trọng số), `fuse_scores.py` với nhiều mô hình (kết hợp score), `eval_la19.py`, `score_aasist.py` (mô hình đối chiếu XLS-R + AASIST), `probe_vi.py`, `bona_acoustics.py`, `h8_noise.py` (phân tích dữ liệu tiếng Việt), `viz_*.py` (hình minh họa).
