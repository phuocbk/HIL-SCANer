# Log chạy thẳng và Actor tương ứng

## Bản ghi đã chọn

Nguồn: `hdsac_skills/straight_path100_phuoc10_smooth_v1/20260721_171217`, scenario `phuoc10.sce` trong **SCANeR**. Đây là log mô phỏng thật đã lưu, không phải kết quả thử trên QCar.

| Chỉ số | Episode 1 |
| --- | --- |
| Số transition | 40 |
| Kết thúc | `goal_region` |
| Thời lượng theo episode summary | 9,112 giây |
| Vận tốc trung bình theo episode summary | 10,859 km/h trong mô phỏng |
| Người can thiệp / cờ va chạm / cờ offroad | 0 / 0 / 0 |
| Độ lệch làn tuyệt đối lớn nhất | 0,3363 m |
| RMSE độ lệch làn | 0,1926 m |

Độ lệch làn được tính trên 40 trạng thái trước hành động và trạng thái cuối sau hành động. Các khoảng cách là mét của mô phỏng xe kích thước thật, không phải sai số dự báo trên QCar tỉ lệ nhỏ. Tuyến log là đường gần thẳng theo waypoint; không tự điều chỉnh hoặc làm mượt số liệu để tạo độ ổn định.

Đây là **một episode ngắn được chọn theo kết quả**, không phải xác nhận model ổn định trên mọi trạng thái. Episode 2 của cùng phiên có 12 bước, kết thúc `user_stop` và có 1 hàng gắn cờ offroad. Toàn bộ phiên được giữ lại để thấy cả phần này. Không dùng riêng episode thành công để báo cáo success rate cho model.

## File

- `episode_001_straight.csv`: 40 bước của lượt chạy thẳng hoàn thành; vận tốc, lệch làn, góc hướng, action ghi nhận và action xác định để so sánh.
- `session_all.csv`: đủ 52 bước của cả phiên, gồm episode 2 bị ngắt và có offroad.
- `recorded_transitions.npz`: observation/next observation 444 chiều, action và các cờ tương ứng, phục vụ inference offline trên TX2.
- `provenance.json`: đường dẫn nguồn tương đối, SHA256, metadata và thống kê cả hai episode.
- `../../models/straight/`: Actor, manifest và fixture kiểm chứng. Dùng `--model straight`; không dùng model quay/đi theo tuyến của `hacf` để thay thế.

## Thử trên TX2

Nếu đã clone bản trước, cập nhật từ main (bản cũ có thể đang ở tag):

```bash
cd HIL-SCANer
git fetch origin
git checkout main
git pull --ff-only origin main
python3 scripts/check_environment.py
python3 run_agent.py self-test --model straight
python3 replay_straight_log.py --output results/straight_recorded_replay.json
python3 run_agent.py benchmark --model straight --iterations 2000 --output results/straight_tx2_benchmark.json
```

Nếu NumPy chưa có, cài theo README gốc. Để thử CUDA với PyTorch đã tương thích môi trường TX2:

```bash
python3 run_agent.py self-test --model straight --backend torch --device cuda
python3 replay_straight_log.py --backend torch --device cuda --output results/straight_recorded_replay_cuda.json
```

`replay_straight_log.py` đưa observation đã ghi qua Actor để kiểm tra tính tương đương tính toán trên thiết bị mới. Nó không phát lại lệnh vào động cơ, không chạy theo thời gian thực, và không tạo kết quả giữ làn mới. `--all-episodes` bao gồm cả 12 bước của episode bị ngắt.

## Quan hệ giữa Actor và log

Actor gốc: `hdsac_models/straight_path100_200deg_transfer/hdsac_straight_200deg.pt`. Đã xác nhận tensor Actor trong checkpoint này giống hệt checkpoint cuối phiên log. Cấu hình phiên có bật online training nhưng metrics không có bản cập nhật nào, update counter bằng 0 và không có HUMAN intervention trong toàn phiên.

Phiên ghi log dùng **policy ngẫu nhiên**. Bản triển khai dùng **mean action xác định**, do đó không mong đợi action tính lại giống `recorded_agent_*` từng hàng. Cột `deterministic_actor_*` là giá trị tính lại từ Actor cố định, không phải hành động đã thực thi. `executed_*` là action collector ghi sau các giới hạn. Vận tốc mô phỏng giới hạn theo cấu hình 12 km/h, throttle tối đa 0,25; đây không phải cấu hình đã được hiệu chuẩn cho xe thật.

Checkpoint cũ không có trường action scaling nhưng hai biên đối xứng [-1, 1]; linear và piecewise zero-centered cho kết quả như nhau. Scale góc lái vẫn theo quy ước vô lăng SCANeR 200°, không phải góc bánh QCar.

## Để xe thật đi thẳng

Log chỉ dùng kiểm tra/tái hiện observation. Khi chạy QCar, Actor phải nhận **LiDAR, vận tốc, phản hồi lái, vị trí/hướng và tuyến đường hiện tại của xe** qua adapter, rồi action được đổi sang bộ điều khiển QCar đã hiệu chuẩn. Không replay các cột steering/throttle của log mô phỏng vào PWM. Repo hiện chưa có adapter thiết bị QCar được xác minh, nên các lệnh trên mới kiểm tra inference trên TX2, chưa điều khiển xe tự giữ làn.
