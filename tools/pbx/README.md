# Tổng đài demo: gọi điện thoại thật vào VoiceGuard

Tổng đài Asterisk chạy trên cùng máy với VoiceGuard. Đường đi của một cuộc gọi:

```
Điện thoại (Linphone)  ─┐
                        ├─ SIP/RTP, G.711 ─> Asterisk ─┬─ MixMonitor: ghi âm cuộc gọi
Kẻ gian (baresip,      ─┘   (số máy lẻ 1000)           └─ AudioSocket ─> audiosocket_bridge.py ─> VoiceGuard
 phát file giọng nhân bản)                                  8 kHz              16 kHz, POST /v1/calls/...
```

Hai tài khoản SIP dùng cùng số gọi đến 0901234567, là số của một khách hàng đã đăng ký. Đây là kịch bản giả mạo khách hàng: kẻ gian giả cả số gọi đến lẫn giọng nói, nên lớp lọc theo số không chặn được, và chỉ mô hình phân biệt được hai cuộc gọi.

## Cài đặt (một lần)

```bash
sudo apt install -y asterisk baresip
sudo tools/pbx/install.sh          # tạo mật khẩu SIP, cấu hình Asterisk và baresip
sudo cat /etc/asterisk/voiceguard-passwords.txt
```

Trên điện thoại, mở Linphone 6 và thêm tài khoản: chạm ảnh đại diện, chọn Add an account rồi Third party SIP account. Điền tên người dùng `khach01`, tên miền là địa chỉ IP của laptop (`hostname -I`), giao thức UDP. Theo mặc định, tài khoản điện thoại không cần mật khẩu: Linphone 6.2 trên Android gửi digest không khớp với mật khẩu đã đặt, nên Asterisk không đòi xác thực tài khoản này. Vì vậy chỉ dùng trên mạng riêng. Đặt `PHONE_AUTH=1` khi chạy `install.sh` để bật lại mật khẩu. Tổng đài chỉ nhận codec PCMU (G.711 μ-law); nếu cuộc gọi bị từ chối, bật PCMU trong cài đặt âm thanh của Linphone. Điện thoại và laptop phải cùng một mạng. Ở phòng bảo vệ, nên phát Wi-Fi từ laptop hoặc dùng router riêng, vì Wi-Fi công cộng thường chặn các máy kết nối trực tiếp với nhau. Nếu tường lửa đang bật, mở cổng 5060/udp và dải RTP 10000–20000/udp của Asterisk.

## Chạy demo

Terminal 1, VoiceGuard. Tệp `registered.txt` chứa số 0901234567:

```bash
VG_API_KEY=<khóa> VG_ADMIN_PASSWORD=<mật khẩu> VG_REGISTERED=registered.txt \
  uvicorn voiceguard.api:app --host 0.0.0.0 --port 8000
```

Terminal 2, cầu nối:

```bash
VG_API_KEY=<khóa> python tools/pbx/audiosocket_bridge.py --url http://127.0.0.1:8000
```

Mở bảng điều khiển `http://localhost:8000/`, màn hình Cuộc gọi trực tiếp.

- **Cuộc gọi thật:** trên điện thoại, gọi `1000` bằng tài khoản `khach01` và nói vài câu. Cuộc gọi hiện trên bảng điều khiển, mức rủi ro cập nhật mỗi 2 giây.
- **Cuộc gọi giả mạo:** chạy `tools/pbx/call_fake.sh <tệp giọng nhân bản>`. Tệp được phát qua cuộc gọi SIP với codec G.711, cùng đường đi với cuộc gọi thật.

Asterisk ghi âm mọi cuộc gọi vào `/var/spool/asterisk/monitor/voiceguard-<id>.wav`, tương ứng với hệ thống ghi âm của tổng đài doanh nghiệp. Mã `voiceguard-<id>` hiện trong ngăn chi tiết của bảng điều khiển ở dòng "Mã file ghi âm". VoiceGuard chỉ tự giữ bản sao cho cuộc gọi bị gắn cờ, tức `VG_RECORD=flagged` (mặc định); muốn giữ mọi cuộc gọi khi thử thì đặt `VG_RECORD=all`. Cầu nối in score của từng window ra terminal.

## Đã kiểm tra

Ngày 13-12-2026, trên Ubuntu 24.04, Asterisk 20.6, baresip 1.0 và Linphone 6.2 (Android), với mô hình `VG_RANDOM=tiny`:

- Cuộc gọi từ điện thoại tới 1000 được ghi âm, mở phiên VoiceGuard với số 0901234567 (khách hàng đã đăng ký) và được chấm theo từng window.
- `call_fake.sh` gọi tới 1000 qua G.711 64 kbit/s; cuộc gọi đóng khi hết tệp.

## Kiểm tra không cần Asterisk

`audiosocket_bridge.py` đã được kiểm tra với VoiceGuard chạy `VG_RANDOM=tiny` và một client giả đóng vai Asterisk. Client gửi số gọi đến qua `/meta`, sau đó gửi khung AudioSocket 8 kHz 20 ms. Cả năm window của 12 giây âm thanh đều được chấm, và cuộc gọi đóng khi cúp máy.
