# Production-Grade Flowpilot ADAS Vision Pipeline (3D Lanes & Lead Vehicle)

Hệ thống thị giác máy tính hỗ trợ lái xe nâng cao (ADAS Perception Pipeline) được trích xuất độc lập từ mô hình đa nhiệm `supercombo.onnx` của [flowdriveai/flowpilot](https://github.com/flowdriveai/flowpilot) (Comma.ai Openpilot).

Dự án loại bỏ 100% các thành phần phức tạp không cần thiết (CAN bus, Panda, Cereal IPC, Cap'n Proto, ZMQ, Android NDK), chỉ giữ lại phần thị giác AI thuần túy chạy trực tiếp bằng **`numpy`**, **`opencv-python`**, và **`onnxruntime`**.

---

## 1. Giao Diện On-Road Chuẩn Flowpilot / Openpilot Gốc

Giao diện hiển thị được tái tạo chính xác 100% theo mã nguồn giao diện gốc của Flowpilot (`selfdrive/ui/java/ai.flow.app/OnRoadScreen.java` và `Draw.java`):

1. **Dải đường dẫn xe chạy (Electric Blue Path Ribbon)**:
   - Dải ruy băng màu xanh dương điện quang signature của Flowpilot (`RGB: 0, 162, 255`), uốn lượn theo quỹ đạo xe chạy (`plan`) và mờ dần về phía đường chân trời.
2. **Vạch làn đường trắng (White Lane Lines)**:
   - Hai vạch làn chính và các làn phụ màu trắng sáng/xám (`RGB: 220, 220, 220`) với độ mờ điều chỉnh theo độ tin cậy của AI.
3. **Tam giác định vị xe Lead (Inverted Lead Chevron Triangle)**:
   - Biểu tượng tam giác nhọn hướng xuống (`▼`) kinh điển của Comma/Flowpilot gắn trực tiếp trên nóc/đuôi xe lead (`colorLead = RGB(196, 196, 196)`), tự động chuyển sang đỏ cảnh báo khi khoảng cách quá gần.
   - Kèm vạch radar hình vòng cung phản xạ trên mặt đường và thẻ cự ly mét (`XX.X m`).
4. **Viền trạng thái toàn màn hình (Fullscreen Engagement Border)**:
   - Viền dày 14px bao quanh 4 cạnh màn hình theo chuẩn Openpilot:
     - 🟢 **Xanh lá (`RGB: 43, 143, 40`)**: Trạng thái bám đuôi an toàn (Engaged).
     - 🔴 **Đỏ cảnh báo (`RGB: 222, 15, 15`)**: Nguy cơ va chạm (Warning / Critical Alert).
     - 🔵 **Xanh than (`RGB: 23, 51, 73`)**: Trạng thái đường thoáng / Disengaged.
5. **Cụm đồng hồ tốc độ tối giản (Top-Center Speedometer)**:
   - Con số tốc độ lớn, đậm nét ở chính giữa phía trên kèm đơn vị `km/h`.
6. **Thẻ điều khiển hành trình "MAX" (Top-Left Cruise Card)**:
   - Hộp hiển thị tốc độ cài đặt tối đa `MAX 80 km/h` góc trên bên trái.
7. **Hộp cảnh báo phanh khẩn cấp (Bottom Alert Banner)**:
   - Tự động bật lên ở đáy màn hình khi xe phía trước phanh gấp hoặc cự ly dưới ngưỡng an toàn (`BRAKE! VEHICLE AHEAD`).

---

## 2. Cấu Trúc Thư Mục

```
swingpilot/
├── models/
│   └── supercombo.onnx          # Trọng số ONNX gốc Flowpilot (54MB)
├── lead_detector.py             # Engine xử lý: YUV420 tensor, ONNX session, Auto-calib, 3D math
├── demo.py                      # Executable chạy video/webcam, vẽ HUD 3D thời gian thực
├── requirements.txt             # onnxruntime, opencv-python, numpy
└── README.md
```

---

## 3. Cài Đặt & Chạy Thử

### Cài đặt thư viện:
```bash
pip install -r requirements.txt
```

### Chạy với Video Camera Hành Trình (Dashcam):
```bash
python demo.py --source "vd_highway.mp4"
```

### Chạy với màn hình thu nhỏ (Tăng tốc độ hiển thị):
```bash
python demo.py --source "vd_highway.mp4" --scale 0.75
```

### Chạy với Webcam / Live Camera:
```bash
python demo.py --source 0
```

### Chạy với GPU (NVIDIA CUDA):
```bash
python demo.py --source "vd_highway.mp4" --gpu
```

### Chạy với Video Cao tốc Pháp Vân - Cầu Giẽ (highway_hanoi.mp4):
Video này có 110 giây đầu là đường nhánh dẫn / hầm chui nút giao Pháp Vân. Chạy trực tiếp vào đoạn cao tốc thẳng với góc pitch chuẩn:
```bash
python demo.py --source "highway_hanoi.mp4" --pitch -6.5 --start-sec 113 --scale 0.75
```

### Phím tắt điều khiển khi chạy:
- `Space`: **Tạm dừng / Tiếp tục** xem video (Pause / Play toggle).
- `d` / `l`: **Tua tới +5 giây** (+150 frames) trên video đã ghi.
- `a` / `j`: **Tua lùi -5 giây** (-150 frames) trên video đã ghi.
- `h`: **Bật / Tắt đường căn chân trời (Horizon Guide)** & trục tâm kính lái để căn giá đỡ điện thoại khi xe đậu.
- `m`: **Bật / Tắt âm thanh cảnh báo** (Mute / Unmute Toggle).
- `1` - `4`: Chuyển nhanh dải tốc độ mô phỏng (`1`: 50 km/h, `2`: 70 km/h, `3`: 90 km/h, `4`: 110 km/h).
- `0`: Trả về tốc độ thị giác tự động từ visual odometry AI.
- `[` / `-`: Hạ nhanh góc pitch camera (-0.5°) $\to$ Đẩy đường chân trời xuống thấp.
- `]` / `+`: Nâng nhanh góc pitch camera (+0.5°) $\to$ Nâng đường chân trời lên cao.
- `{` / `}`: Tinh chỉnh góc pitch camera siêu mịn (-0.1° / +0.1°).
- `s`: Ẩn / Hiện thanh điều khiển Sidebar chuẩn Flowpilot.
- `l`: Ẩn / Hiện hiển thị vạch kẻ làn đường trắng.
- `r` hoặc `c`: Đặt lại (reset) bộ nhớ ẩn RNN và bộ lọc góc xoay camera.
- `q` hoặc `ESC`: Thoát ứng dụng.

---

## 4. Hệ Thống Cảnh Báo Khoảng Cách An Toàn Cao Tốc (Nghị Định 168/2024/NĐ-CP)

Dự án tích hợp module chuyên dụng `HighwaySafetyAdviser` tuân thủ quy chuẩn khoảng cách an toàn tối thiểu theo Nghị định 168/2024/NĐ-CP và Luật Trật tự, An toàn giao thông đường bộ:

| Tốc độ xe chạy ($v$) | Khoảng cách an toàn tối thiểu | Âm thanh giọng nói thông báo |
| :--- | :--- | :--- |
| $v < 60 \text{ km/h}$ | **$35\text{ m}$** | *"Cảnh báo giới hạn khoảng cách 35 mét"* + 2 tiếng chuông Ting Ting |
| $60 \le v < 80 \text{ km/h}$ | **$55\text{ m}$** *(Ví dụ: chạy 70 km/h mà cự ly < 55m)* | *"Cảnh báo giới hạn khoảng cách 55 mét"* + 2 tiếng chuông Ting Ting |
| $80 \le v < 100 \text{ km/h}$ | **$70\text{ m}$** | *"Cảnh báo giới hạn khoảng cách 70 mét"* + 2 tiếng chuông Ting Ting |
| $v \ge 100 \text{ km/h}$ | **$100\text{ m}$** | *"Cảnh báo giới hạn khoảng cách 100 mét"* + 2 tiếng chuông Ting Ting |

### 🛡️ Triết lý Thiết Kế: Tiện dụng, Tránh Gây Hoảng Loạn (Anti-Panic Architecture)
1. **Phân cấp 2 tầng cảnh báo:**
   - **Tầng 1 - Nhắc nhở cự ly (Advisory - Màu Vàng Hổ Phách Amber `#FFA500`):**
     - Khi cự ly nhỏ hơn ngưỡng luật định theo tốc độ, viền màn hình chuyển sang màu Cam/Hổ phách dịu mắt.
     - Hiển thị thẻ HUD bo tròn sang trọng: `GIỮ KHOẢNG CÁCH AN TOÀN (NĐ 168/2024) | Hiện tại: XX.X m | Quy định: > YY m (ZZ km/h)`.
     - Phát giọng nói tiếng Việt chuẩn kèm 2 tiếng chuông "Ting... Ting" êm ái cách nhau chuẩn xác **500ms**.
   - **Tầng 2 - Nguy cơ va chạm khẩn cấp (Critical Collision Warning - Màu Đỏ):**
     - Chỉ kích hoạt khi $d < 12\text{m}$ hoặc $\text{TTC} < 2.2\text{s}$. Viền chuyển sang Đỏ rực và HUD báo `PHANH KHẨN CẤP / BRAKE!`.
2. **Chống cảnh báo giả & Lọc dao động:**
   - Chỉ áp dụng với xe cùng làn (`is_same_lane = True`).
   - Khử nhiễu nháy đèn (Debounce 3 khung hình) và trễ ngưỡng phục hồi (Hysteresis +3.0m).
   - Cooldown âm thanh 10 giây tránh lặp lại liên tục gây ức chế cho người lái.
3. **Động cơ âm thanh nền không độ trễ:**
   - Sử dụng Windows Multimedia API (`winmm.dll`) chạy trên Daemon Thread riêng biệt, không chiếm dụng tài nguyên và đảm bảo pipeline thị giác đạt FPS tối đa.

---

## 5. Hướng Dẫn Kết Nối Điện Thoại Làm Camera Hành Trình & Đo Thực Tế

### 📱 Bước 1: Kết nối Camera Điện thoại vào Máy tính

#### Cách 1: Dùng Iriun Webcam hoặc DroidCam qua cáp USB (Khuyên dùng nhất trên xe ô tô)
1. Tải app **Iriun Webcam** (hoặc **DroidCam**) trên cả Điện thoại (Android/iOS) và Máy tính Windows.
2. Cắm cáp sạc USB (Type-C / Lightning) từ điện thoại vào laptop (bật USB Debugging nếu là Android).
3. Mở app trên điện thoại và máy tính $\to$ Hình ảnh camera sẽ truyền mượt mà với độ trễ siêu thấp (< 40ms) mà **không cần Wi-Fi**.
4. Chạy công cụ kiểm tra cổng camera:
   ```bash
   python camera_tool.py
   ```
   *(Công cụ sẽ tự động nhận diện và hiển thị chỉ số Camera Index, ví dụ Camera 1 hoặc 2)*.

#### Cách 2: Dùng Wi-Fi / Điểm phát sóng di động (IP Webcam)
1. Mở app **IP Webcam** (trên Android) hoặc **RTSP Camera** (trên iOS).
2. Bật Hotspot trên điện thoại cho laptop kết nối vào.
3. Bấm "Start Server" trên app điện thoại $\to$ Lấy link stream (ví dụ: `http://192.168.43.1:8080/video`).
4. Kiểm tra trước bằng lệnh:
   ```bash
   python camera_tool.py --url "http://192.168.43.1:8080/video"
   ```

---

### 🚗 Bước 2: Đo Thực Tế Ngoài Đường

#### TH1: Xe Ô Tô Đứng Yên (Căn Chỉnh Giá Đỡ & Kiểm Tra Đo Khoảng Cách Tĩnh)
1. Đậu xe nổ máy nhưng giữ số P / phanh tay. Gắn điện thoại vào giá đỡ sau gương chiếu hậu (chính giữa kính lái, hướng camera thẳng về phía trước).
2. Chạy ứng dụng ADAS:
   ```bash
   # Nếu kết nối qua USB (Camera index 1):
   python demo.py --source 1

   # Nếu kết nối qua URL Wi-Fi:
   python demo.py --source "http://192.168.43.1:8080/video"
   ```
3. **Căn chỉnh đường chân trời:** Nhấn phím `'h'` để bật vạch chân trời Cyan (`HORIZON GUIDE`). Nhấn phím `'['` hoặc `']'` để nâng/hạ vạch kẻ sao cho trùng khít với đường chân trời thực tế nhìn qua kính lái. Nhấn `'h'` để tắt vạch.
4. **Đo khoảng cách tĩnh:** Đậu xe sau một xe khác ở các cự ly biết trước (ví dụ 5m, 10m, 20m) $\to$ Quan sát số đo mét hiển thị trên tam giác Comma Chevron.
5. **Cơ chế chống báo động giả khi dừng xe:** Khi xe đứng yên ($v < 15\text{ km/h}$), HUD hiển thị `ND 168: STANDBY` và `0 km/h`, đo cự ly chính xác nhưng **tuyệt đối không phát còi cảnh báo cao tốc** để tránh làm phiền tài xế.

#### TH2: Xe Ô Tô Chuyển Động Trên Đường (Lái Xe Thực Tế)
1. Cho xe lăn bánh trên đường gom hoặc cao tốc.
2. Hệ thống tự động kích hoạt:
   - Đo vận tốc thực tế từ camera thông qua mạng nơ-ron Visual Odometry của Comma AI.
   - Bám dải đường dẫn màu xanh điện quang (Electric Blue Ribbon) và vạch kẻ làn trắng 3D.
   - Khi xe chạy đạt dải tốc độ (ví dụ 70 km/h) và tiếp cận xe trước trong cự ly $< 55\text{m}$:
     - Viền màn hình chuyển sang màu Vàng Hổ Phách Amber dịu mắt.
     - HUD hiển thị thẻ: `GIỮ KHOẢNG CÁCH AN TOÀN (NĐ 168/2024) | Hiện tại: XX.X m | Quy định: > 55 m (70 km/h)`.
     - Loa phát câu thông báo tiếng Việt chuẩn: *"Cảnh báo giới hạn khoảng cách 55 mét"* kèm 2 tiếng chuông Ting Ting cách nhau 500ms.


#   s w i n g p i l o t  
 