# HIL-SCANer — H-DSAC / HACF inference trên Jetson TX2

Gói inference độc lập được tách từ dự án SCANeR hiện có. Có sẵn các trọng số Actor sau:

| Tùy chọn | Model | Checkpoint |
| --- | --- | --- |
| `--model hacf` (mặc định) | HACF / RM36, threshold30 sticky history | Mốc 6.000 bước trong manifest đánh giá RM36 |
| `--model hdsac` | H-DSAC baseline | Mốc 6.000 bước trong manifest đánh giá HDSAC |
| `--model straight` | H-DSAC Actor chạy thẳng, scale lái SCANeR 200° | Actor trùng với phiên log `phuoc10/20260721_171217` |

Đây là các checkpoint đã được giữ lại trong dự án, **chưa được chọn là checkpoint tốt nhất**. Đường dẫn nguồn tương đối và SHA256 nằm trong `models/<model>/manifest.json`. Với thử nghiệm đi thẳng, xem [log và hướng dẫn riêng](logs/straight/README.md): có 40 bước AUTO thành công trong SCANeR và toàn bộ phiên 52 bước để đối chiếu.

**Trạng thái:** đã đối chiếu inference và tiền xử lý với code gốc trên máy Windows/CPU. Chưa đo trên TX2 và chưa tích hợp driver cảm biến/chấp hành QCar. Các lệnh dưới đây chạy Actor và benchmark; không phát lệnh động cơ. Có thể dùng trên Jetson để kiểm tra tính khả thi trước khi kết nối xe.

## 1. Tải và chạy ngay trên TX2

```bash
git clone https://github.com/phuocbk/HIL-SCANer.git
cd HIL-SCANer
python3 scripts/check_environment.py
```

Runtime hỗ trợ Python 3.6 trở lên. Bản CPU chỉ cần NumPy, không cần SCANeR, CUDA, PyTorch, Gym hay Stable-Baselines3.

Nếu máy chưa có NumPy, có thể dùng gói hệ thống Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y python3-numpy
```

Hoặc, nếu dùng virtualenv Python 3.6 với pip, cài `python3 -m pip install -r requirements-tx2.txt`. File này ghim NumPy 1.19.5 cho Python 3.6; không dùng file ghim cũ này với Python mới trên máy phát triển.

Chạy xác minh trước, rồi đo:

```bash
python3 run_agent.py self-test --model hacf
python3 run_agent.py self-test --model hdsac
python3 -m unittest discover -s tests -v
python3 run_agent.py infer --model hacf --input examples/hacf_observation.json
python3 run_agent.py benchmark --model hacf --iterations 2000 --output results/hacf_tx2_cpu.json
python3 run_agent.py benchmark --model hdsac --iterations 2000 --output results/hdsac_tx2_cpu.json
```

File ví dụ của `hacf` và `hdsac` là **dữ liệu tổng hợp để kiểm tra chức năng**; model `straight` dùng observation đã ghi từ SCANeR. Không file nào là cảm biến QCar trực tiếp. `self-test` đối chiếu 70 đầu vào/model cho `hacf`/`hdsac`, 52 observation đã ghi cho `straight`. Sai số có thể khác nhẹ giữa các nền tảng; sai số vượt tolerance sẽ dừng chương trình.

Benchmark báo median, mean, p95, p99, max, môi trường và bộ nhớ tiến trình trên Linux. Phép đo gồm kiểm tra đầu vào, Actor batch 1 và copy dữ liệu, **chưa gồm cảm biến, tiền xử lý, định vị và chấp hành**. Không suy ra tần số điều khiển toàn xe chỉ từ con số này. File kết quả không ghi đè file cũ.

## 2. Tùy chọn PyTorch CPU/CUDA

Nếu TX2 đã có PyTorch tương thích JetPack, không cần cài lại:

```bash
python3 scripts/check_environment.py
python3 run_agent.py self-test --model hacf --backend torch --device cpu
python3 run_agent.py self-test --model hacf --backend torch --device cuda
python3 run_agent.py benchmark --model hacf --backend torch --device cuda --iterations 2000 --output results/hacf_tx2_cuda.json
```

TX2 thuộc nhánh JetPack 4; Python/PyTorch/CUDA cần khớp hệ điều hành đang có trên xe. Không áp dụng hướng dẫn JetPack 5/6 dành cho phần cứng khác. Với JetPack 4.x và Python 3.6, NVIDIA có các wheel PyTorch tương ứng, ví dụ 1.10. Xem [PyTorch for Jetson — NVIDIA](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048) và [thông báo JetPack 4.6.6/TX2 — NVIDIA](https://forums.developer.nvidia.com/t/announcing-end-of-life-for-nvidia-jetpack-4-with-the-release-of-jetpack-4-6-6/314302).

Gói không tự flash JetPack hay thay thế môi trường Quanser. PyTorch hiện đại trên Windows chỉ được dùng để xuất trọng số sang NumPy; TX2 không cần đọc pickle/checkpoint huấn luyện của phiên bản PyTorch đó.

## 3. Hợp đồng đầu vào: path100, 444 giá trị

| Vị trí | Nội dung | Chuẩn hóa gốc |
| --- | --- | --- |
| 0 | Vận tốc dọc xe, m/s | `clip(speed_mps * 3.6 / 100, -1, 1.5)` |
| 1 | Độ lệch ngang, m | `clip(lane_gap / 5, -2, 2)` |
| 2 | Góc hướng đường trừ hướng xe, rad | `clip(wrapped_error / pi, -1, 1)` |
| 3 | Phản hồi góc lái theo quy ước SCANeR | `clip(steer / 3.490658504, -1, 1)` |
| 4–243 | 240 bin LiDAR 360° | Khoảng cách gần nhất/bin, chia 80 m; bin không hit = 1 |
| 244–443 | 100 điểm đường đi trong hệ tọa độ xe | Xen kẽ `[forward/50, left/10]` |

LiDAR: bin 0 bắt đầu ở -pi, tăng theo góc sensor gốc, wrap tại +pi. Hàm `lidar_bins` bỏ khoảng cách không hữu hạn, <=0 và >80 m; tiêu chí chất lượng gốc là ít nhất 10 hit hợp lệ. Phải xác nhận chiều quay, yaw lắp đặt và góc của LiDAR thật trước khi dùng.

`agent/route.py` giữ lại hình học polyline từ code gốc: project vị trí lên đoạn đường gần nhất, lấy 100 điểm từ 0,5 m đến 50 m phía trước, xoay về trục forward/left của xe. Điểm vượt cuối tuyến được giữ tại cuối tuyến. Quy ước lane gap: xe ở bên trái đường có lane gap âm. Vị trí xe và polyline phải cùng hệ tọa độ mét; heading tính bằng radian, tăng ngược chiều kim đồng hồ trong hệ x/y tương ứng.

`agent/observation.py` cung cấp `lidar_bins` và `path100`. Đây là schema `path100`; dù cùng kích thước 444, không thay bằng schema `paper444` vì thứ tự và chuẩn hóa khác nhau.

Ví dụ tích hợp vòng xử lý hiện có:

```python
from agent.policy import Policy
from agent.observation import lidar_bins, path100
from agent.route import ScenarioPolylineRoute

policy = Policy('hacf', backend='numpy')
route = ScenarioPolylineRoute('0,0;100,0')  # Ví dụ; thay bằng tuyến đã định vị/đăng ký của bạn.

# Các biến dưới đây phải được adapter cảm biến cung cấp cùng hệ tọa độ và thời điểm.
# x, y, heading_rad, speed_mps, steering_feedback_in_training_units
# lidar_angles_in_training_frame_rad, lidar_distances_m
gap, _, angle, _, _ = route.live_values(x, y, heading_rad)
local_path = route.local_path_points(x, y, heading_rad, 100, 50.0)
rays, lidar_valid = lidar_bins(lidar_angles_in_training_frame_rad, lidar_distances_m)
if not lidar_valid:
    raise RuntimeError('LiDAR không hợp lệ; adapter xe phải xử lý dừng')
obs = path100(speed_mps, gap, angle, steering_feedback_in_training_units, rays, local_path)
action = policy.act(obs)
# action[0]: steering; action[1]: acceleration, đều theo quy ước policy SCANeR.
```

## 4. Đầu ra và phần cần nối trên QCar

Actor là MLP `444 → 256 → 256 → 256 → 4`, GELU chính xác. Bản xác định lấy `tanh(mean)` của hai đầu ra đầu tiên, rồi scale theo checkpoint. Hai đầu ra còn lại là log-std của policy ngẫu nhiên lúc huấn luyện. Không sampling khi triển khai bản này.

**Không truyền trực tiếp action sang PWM/điện áp/góc bánh QCar.** Trong mô phỏng, steering được scale theo góc vô lăng 200°, còn acceleration dương/âm được diễn giải qua gas/brake. Đây không phải góc bánh trước hoặc đơn vị m/s² đã được hiệu chuẩn cho QCar.

Adapter QCar cần cung cấp:

1. Vị trí và heading từ hệ định vị, tuyến đường trong cùng hệ tọa độ.
2. Vận tốc dọc, phản hồi lái đã đổi về quy ước huấn luyện, LiDAR đã hiệu chỉnh góc và tầm đo.
3. Timestamp/chất lượng dữ liệu để xử lý dữ liệu cũ hoặc mất cảm biến.
4. Bộ đổi action sang điều khiển QCar có hiệu chuẩn, giới hạn vận tốc/lái, watchdog và cơ chế dừng.

Tuyến nhìn trước 50 m và thang LiDAR 80 m đến từ mô phỏng xe kích thước thật. QCar tỉ lệ nhỏ và cảm biến thực có thể không tái tạo được phân bố này. Không tự chia mọi khoảng cách cho 10: cần thiết kế phép đổi observation/action nhất quán rồi kiểm thử hoặc fine-tune. Tốc độ inference đạt yêu cầu không chứng minh sim-to-real thành công.

Các checkpoint được huấn luyện ở 10 Hz. Đo vòng kín trên xe ở tần số mục tiêu, gồm tuổi dữ liệu và deadline miss; không tăng tần số policy chỉ vì Actor chạy nhanh. Khởi đầu kiểm tra cảm biến/inference ở chế độ không điều khiển cơ cấu chấp hành.

Ở nhánh HACF/RM36 đã chọn, filter áp dụng cho dữ liệu HUMAN lúc huấn luyện; evaluator AUTO gốc chỉ chạy Actor. Vì vậy gói frozen inference này không chứa Critic, optimizer, replay buffer hay history filter. Đây không phải gói tiếp tục huấn luyện HACF hoặc hệ thống takeover.

## 5. Kiểm chứng và tái xuất trên máy phát triển

`validation/export_verification.json` ghi kết quả đối chiếu với Actor/scaling/observation gốc. Mỗi model có 70 fixture tổng hợp; kiểm tra preprocessing có 5 vị trí trên tuyến và LiDAR tổng hợp. Các kiểm tra này xác minh tính tương đương số học, không đo khả năng lái xe.

Riêng `straight`, kiểm chứng 52 observation đã ghi nằm trong `validation/straight_export_verification.json`; nguồn và giới hạn của log ở `logs/straight/provenance.json`. Tái xuất bằng `python tools/export_straight.py --project /path/to/SCANeRstudio_2022`.

Để tái xuất từ dự án gốc, dùng Python 3.9+ có NumPy/PyTorch trên máy phát triển:

```bash
python tools/export_models.py --project /path/to/SCANeRstudio_2022
```

Exporter xác minh SHA checkpoint với manifest đánh giá trước khi đọc, chỉ xuất Actor, metadata chọn lọc và fixture. Nó không sửa dự án gốc. Chỉ dùng checkpoint cục bộ tin cậy vì định dạng checkpoint huấn luyện được đọc qua PyTorch pickle. Để thêm checkpoint khác, phải chọn lại nguồn/metadata tương ứng trong exporter; không đổi nhãn model rồi dùng trọng số khác schema.

Không đưa vendor SDK, DLL Windows, bản cài SCANeR, dữ liệu camera, video, replay hoặc toàn bộ lịch sử thí nghiệm vào repo. Runtime chỉ phụ thuộc các file trong gói này.
