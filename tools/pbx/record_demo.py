"""Record a video of the whole demo: several calls at once, real and cloned-voice calls through the demo PBX, and the
dashboard handling them, with the sound of every call recording played back in the dashboard.

Needs the VoiceGuard service and the AudioSocket bridge (tools/pbx/run_demo.sh, VG_RECORD=flagged or all) and
Asterisk with the demo config (tools/pbx/install.sh). A headless Chromium drives the dashboard and Playwright records it;
captions say what each scene shows. Playwright records no sound, so the script notes when each call is placed and when
each recording is played, and ffmpeg mixes those sounds into the video at the same moments.

Scenes:
  1. three calls at once from the simulated PBX connector (tools/pbx/stream_call.py): two registered customers with
     their real voice (Messenger/Opus and a PBX line/G.711) and an unknown number with a cloned voice;
  2. the flagged call's details, with its recording played back;
  3. through Asterisk: the customer 0901234567 calls with a real voice, then an attacker spoofs the same number and
     plays a cloned voice from a softphone (tools/pbx/call_fake.sh); the agent holds the transaction;
  4. the review queue: listen, note, confirm fraud, the number goes to the blacklist;
  5. a new call from that number is blocked by the number list before any scoring;
  6. a voice message checked as a file over the Messenger channel; 7. the overview.

  VG_API_KEY=<key> VG_ADMIN_PASSWORD=<password> python3 tools/pbx/record_demo.py --samples samples \
      --pbx_real my_call.wav --check clone.mp3 --out demo_video
"""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VENV_PY = os.environ.get("PY", "python")
CAPTION_JS = """t => {
  let d = document.getElementById('demoCaption');
  if (!d) { d = document.createElement('div'); d.id = 'demoCaption';
    d.style.cssText = 'position:fixed;left:50%;bottom:22px;transform:translateX(-50%);z-index:9999;max-width:82%;' +
      'background:rgba(22,34,77,.93);color:#fff;font:600 18px Roboto,Arial,sans-serif;padding:11px 20px;border-radius:8px;' +
      'box-shadow:0 4px 18px rgba(0,0,0,.25);text-align:center;pointer-events:none;line-height:1.35';
    document.body.appendChild(d); }
  d.textContent = t; d.style.display = t ? 'block' : 'none';
}"""


class Recorder:
    def __init__(self, page, url):
        self.page, self.url, self.t0, self.sounds = page, url, time.time(), []

    def now(self):
        return time.time() - self.t0

    def caption(self, text, hold=0.0):
        self.page.evaluate(CAPTION_JS, text)
        if hold:
            self.wait(hold)

    def wait(self, seconds):
        self.page.wait_for_timeout(int(seconds * 1000))

    def nav(self, view):
        self.page.click(f'a[data-v="{view}"]')
        self.wait(1.2)

    def open_row(self, rows):
        rows.first.wait_for(timeout=20000)
        cid = rows.first.get_attribute("data-id")
        rows.first.click()
        self.page.locator("#drawer.on").wait_for(timeout=5000)
        self.wait(1.5)
        return cid

    def close_drawer(self):
        self.page.keyboard.press("Escape")
        self.wait(0.8)

    def play_recording(self, cid, seconds):
        """Play the call's recording in the drawer; its sound is mixed into the video at this moment."""
        if not self.page.locator("#recAudio").count():
            return False
        self.page.locator("#recAudio").scroll_into_view_if_needed()
        self.page.evaluate("() => { const a = document.getElementById('recAudio'); a.muted = true; a.currentTime = 0; a.play(); }")
        self.sounds.append((self.now(), ROOT / "data" / "recordings" / f"{cid}.wav", seconds, 1.0))
        self.wait(seconds)
        self.page.evaluate("() => document.getElementById('recAudio').pause()")
        return True


def stream(path, caller, channel, seconds):
    return subprocess.Popen([VENV_PY, str(HERE / "stream_call.py"), "--file", str(path), "--caller", caller,
                             "--channel", channel, "--seconds", str(seconds)], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def pbx_call(rec, path, sound=True):
    proc = subprocess.Popen([str(HERE / "call_fake.sh"), str(path), "2"], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if sound:
        rec.sounds.append((rec.now() + 0.8, Path(path), None, 0.9))        # the caller's voice, as heard on the line
    while proc.poll() is None:
        rec.wait(0.5)
    rec.wait(2.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--samples", default="samples", help="sample library with the clips named below")
    ap.add_argument("--real_opus", default="asv5_bonafide_02")
    ap.add_argument("--real_line", default="asv5_bonafide_01")
    ap.add_argument("--fake_unknown", default="itw_spoof_07")
    ap.add_argument("--pbx_real", required=True, help="real voice for the customer's call through Asterisk")
    ap.add_argument("--pbx_fake", default="asv5_spoof_04", help="clip id or file played by the attacker softphone")
    ap.add_argument("--check", help="voice message for the file-analysis scene")
    ap.add_argument("--check_channel", default="opus12")
    ap.add_argument("--out", default="demo_video")
    ap.add_argument("--size", default="1440x900")
    args = ap.parse_args()
    w, h = map(int, args.size.split("x"))
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lib = Path(args.samples).resolve()
    clips = {c["id"]: lib / c["file"] for c in json.load(open(lib / "manifest.json", encoding="utf-8"))}
    clip = lambda x: clips.get(x, Path(x).resolve())                          # noqa: E731
    customers = [("0912000111", "Khách hàng"), ("0913000222", "Khách hàng")]
    unknown = "0987000333"

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(viewport=dict(width=w, height=h), record_video_dir=str(out / "raw"),
                                  record_video_size=dict(width=w, height=h))
        page = ctx.new_page()
        rec = Recorder(page, args.url)
        page.goto(f"{args.url}/login")
        page.fill("#u", args.user)
        page.fill("#p", os.environ["VG_ADMIN_PASSWORD"])
        page.click("#go")
        page.wait_for_url(f"{args.url}/")
        for number, note in customers:
            page.request.post(f"{args.url}/v1/numbers", form=dict(number=number, list="registered", note=note))
        rec.wait(1.5)
        rec.caption("VoiceGuard: giám định giọng nói cho cuộc gọi tới tổng đài doanh nghiệp, bản 14 lớp trên CPU", 4)

        # 1. three calls at once
        rec.caption("Ba cuộc gọi cùng lúc: hai khách hàng đã đăng ký (Messenger, tổng đài) và một số lạ")
        procs = [stream(clip(args.real_opus), customers[0][0], "opus12", 24)]
        rec.wait(1.0)
        procs.append(stream(clip(args.real_line), customers[1][0], "g711u", 24))
        rec.wait(1.0)
        procs.append(stream(clip(args.fake_unknown), unknown, "g711u", 24))
        rec.wait(9)
        rec.caption("Mức rủi ro cập nhật mỗi 2 giây; cuộc gọi giọng nhân bản từ số lạ chuyển sang Rủi ro cao")
        while any(p.poll() is None for p in procs):
            rec.wait(0.5)
        rec.wait(2.5)
        for p in procs:
            print(p.stdout.read().strip())

        # 2. details of the flagged call, with its recording
        fake_row = page.locator(".section tr.click[data-id]", has_text=unknown[-3:])
        fake_id = rec.open_row(fake_row)
        rec.caption("Chi tiết cuộc gọi bị gắn cờ: score từng window 4 giây so với hai ngưỡng của kênh", 4)
        rec.caption("Bản ghi chỉ được giữ cho cuộc gọi bị gắn cờ; nghe lại ngay trên giao diện")
        rec.play_recording(fake_id, 7)
        rec.close_drawer()

        # 3. through Asterisk: real customer, then a caller-ID spoof with a cloned voice
        rec.caption("Qua tổng đài Asterisk: khách hàng 0901234567 gọi từ điện thoại, giọng thật (G.711)")
        pbx_call(rec, args.pbx_real)
        rec.open_row(page.locator(".section tr.click[data-id]"))
        rec.caption("An toàn: cuộc gọi bình thường tiếp tục, không lưu bản ghi giọng nói", 4)
        rec.close_drawer()
        rec.caption("Kẻ gian giả đúng số 0901234567, phát giọng nhân bản từ softphone qua cùng tổng đài")
        pbx_call(rec, clip(args.pbx_fake))
        spoof_id = rec.open_row(page.locator(".section tr.click[data-id]"))
        rec.caption("Cùng số gọi đến, nhưng giọng bị chấm Rủi ro cao: nhân viên tạm dừng giao dịch", 2)
        page.click('[data-act="hold"]')
        rec.wait(2)
        rec.play_recording(spoof_id, 6)
        rec.close_drawer()

        # 4. review queue: confirm fraud for the unknown number
        rec.nav("review")
        rec.caption("Chuyên viên chống gian lận mở hàng đợi chờ xác minh", 3)
        rec.open_row(page.locator("tr.click[data-id]", has_text=unknown[-3:]))
        rec.caption("Nghe lại đoạn ghi âm trước khi kết luận")
        rec.play_recording(fake_id, 6)
        page.fill("#vnote", "Số lạ, giọng nhân bản; không khớp khách hàng nào. Chặn số.")
        rec.caption("Kết luận gian lận: số 0987000333 được đưa vào danh sách đen", 2)
        page.click('[data-ver="fraud"]')
        rec.wait(3)
        rec.close_drawer()
        rec.nav("numbers")
        rec.caption("Danh sách đen: các cuộc gọi sau từ số này bị chặn trước khi chạy mô hình", 4)

        # 5. the blacklisted number calls again
        rec.nav("live")
        rec.caption("Số 0987000333 gọi lại: bị chặn ngay bởi danh sách đen")
        p = stream(clip(args.fake_unknown), unknown, "g711u", 8)
        while p.poll() is None:
            rec.wait(0.5)
        print(p.stdout.read().strip())
        rec.wait(2.5)
        rec.open_row(page.locator(".section tr.click[data-id]"))
        rec.caption("Chặn do Blacklist: không chạy mô hình, giao dịch bị chặn ngay từ đầu cuộc gọi", 4)
        rec.close_drawer()

        # 6. a voice message checked as a file
        if args.check:
            rec.nav("check")
            rec.caption("Tin nhắn thoại nhận qua Messenger: phân tích tệp với kênh Opus")
            frame = page.frame_locator("#checkFrame")
            frame.locator("#file").set_input_files(args.check)
            rec.wait(1.5)
            frame.locator(f'button.src[data-ch="{args.check_channel}"]').click()
            rec.wait(0.8)
            frame.locator("#go").click()
            frame.locator("#result .verdict").wait_for(timeout=60000)
            rec.wait(5)

        # 7. overview
        rec.nav("overview")
        rec.caption("Báo cáo tổng quan: cuộc gọi, cảnh báo, chặn do danh sách đen, gian lận đã xác nhận", 6)
        rec.caption("")
        rec.wait(0.5)
        duration = rec.now()
        video = page.video.path()
        ctx.close()
        browser.close()

    webm = out / "voiceguard_demo.webm"
    shutil.move(video, webm)
    shutil.rmtree(out / "raw", ignore_errors=True)
    mux(webm, out / "voiceguard_demo.mp4", rec.sounds, duration)


def mux(webm, mp4, sounds, duration):
    """Mix the noted sounds into the video at their moments (Playwright video starts with the page)."""
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(webm)]
    parts, n = [], 0
    for t, path, seconds, gain in sounds:
        if not Path(path).exists():
            print(f"missing sound {path}")
            continue
        cmd += ["-i", str(path)]
        n += 1
        trim = f"atrim=0:{seconds}," if seconds else ""
        parts.append(f"[{n}:a]{trim}aresample=48000,volume={gain},adelay={int(t * 1000)}:all=1[s{n}]")
    if n:
        mix = "".join(f"[s{i}]" for i in range(1, n + 1))
        graph = ";".join(parts) + f";{mix}amix=inputs={n}:normalize=0:duration=longest,apad,atrim=0:{duration:.2f}[a]"
        cmd += ["-filter_complex", graph, "-map", "0:v", "-map", "[a]", "-c:a", "aac", "-b:a", "128k"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "23", str(mp4)]
    r = subprocess.run(cmd)
    print(f"video: {mp4 if r.returncode == 0 else webm}")


if __name__ == "__main__":
    main()
