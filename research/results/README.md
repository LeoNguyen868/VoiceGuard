# Kết quả của bản 14 lớp với ba seed

- `../configs/train_control_L14_head_s2027.json`, `train_control_L14_head_s2028.json`: nhật ký huấn luyện (tham số, EER trên tập dev theo epoch, epoch được giữ) của hai seed bổ sung; seed 2026 là `train_control_L14_head.json`.
- `seeds_L14/control_L14_head_s<seed>_<kênh>_4s.json`: kết quả chấm trên toàn bộ In-the-Wild, window 4 s (EER, khoảng tin cậy 95%, ngưỡng), dùng cho Bảng 4.3 của báo cáo.
- `evalhalf/cmp_evalhalf_4s_<kênh>.md|json`: chênh lệch EER so với mô hình gốc trên nửa In-the-Wild không tham gia chọn lớp (`../splits/itw_eval_half.txt`), kèm khoảng tin cậy 95% bootstrap ghép cặp cho bản 24 lớp và cả ba seed của bản 14 lớp, dùng cho Bảng 4.5.
