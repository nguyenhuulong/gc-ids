# Hướng dẫn chạy toàn bộ thí nghiệm vòng 2 trên máy 2 × RTX 4090

Chỉ cần **một lệnh**: `bash run_all.sh`. Lệnh này lần lượt làm sáu việc:

1. Cài môi trường conda `gcids`. Việc này chỉ làm ở lần chạy đầu, mất khoảng 5–10 phút.
2. Tải dữ liệu nếu chưa có, rồi kiểm tra. Kết quả kiểm tra ghi vào `runs/data_check.txt`.
3. Chạy unit test. Chỉ làm ở lần đầu.
4. Chạy smoke test cả hàng đợi trên dữ liệu giả, khoảng 5 phút. Chỉ làm ở lần đầu.
5. Chạy toàn bộ thí nghiệm E1–E8 theo thứ tự ưu tiên.
6. Phân tích thống kê theo `PREREG.md` và đóng gói file zip kết quả.

Chạy lại đúng lệnh đó bất cứ lúc nào thì chương trình **tự chạy tiếp** từ chỗ đã dừng. Các bước và các lượt chạy đã xong được bỏ qua, nên không mất kết quả nào.

## 1. Chuẩn bị (một lần)

**Bước 1. Tạo token API của Kaggle** để chương trình tự tải dữ liệu:
1. Vào kaggle.com, mở **Settings**, tìm mục **API**, bấm **Create New Token**. Trình duyệt sẽ tải về tệp `kaggle.json`.
2. Chép tệp đó lên máy GPU:

```bash
mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
```

**Bước 2. Giải nén project:**

```bash
unzip gc-ids-r2.4.zip && cd gc-ids
```

Ở lần chạy đầu, `bash run_all.sh` tự tải dữ liệu vào `~/datasets`, kiểm tra số bản ghi chính thức, rồi mới chạy thí nghiệm:

| Bộ dữ liệu | Nguồn tải tự động | Dung lượng | Bắt buộc? |
|---|---|---|---|
| NSL-KDD | GitHub (defcom17/NSL_KDD), không cần token | khoảng 25 MB | có |
| UNSW-NB15 | Kaggle `mrwellsdavid/unsw-nb15` (cần token); dự phòng là bản trên Hugging Face, chỉ được nhận nếu đúng số bản ghi | khoảng 150 MB nén | có |
| CIC-IDS2017 | Kaggle `chethuhn/network-intrusion-dataset` (cần token) | khoảng 230 MB nén | không, nhưng nên có |

Nếu chỉ muốn tải dữ liệu mà chưa chạy thí nghiệm: `bash run_all.sh download`.

Nếu bạn đã có sẵn dữ liệu, có thể chép vào `~/datasets`. Thư mục con đặt thế nào cũng được, và để nguyên file `.zip` cũng được. CIC-IDS2017 nhận cả bản gốc của UNB (`MachineLearningCVE/` hoặc `TrafficLabelling/`), bản sửa lỗi của Engelen et al. và các bản trên Kaggle. Nếu có nhiều bản, chương trình chỉ dùng một và in ra tên bản đã chọn; muốn chọn bản khác thì dùng `CIC_DIR=/đường/dẫn`.

Nếu không có CIC-IDS2017, các nhóm E6, E7 và E8 được **tự bỏ qua**. Khi có dữ liệu, chạy lại `bash run_all.sh` là các nhóm đó được chạy nốt.

## 2. Chạy

```bash
bash run_all.sh                         # mặc định: dữ liệu ~/datasets, mọi GPU đang rảnh, 3 worker/GPU
bash run_all.sh --data /path/datasets   # nếu dữ liệu ở chỗ khác
bash run_all.sh --gpus 0                # chỉ dùng GPU 0 (khi đồng nghiệp đang dùng GPU 1)
```

Chương trình tự chạy trong phiên **tmux** tên `gcids`, nên thoát SSH hay đóng terminal không làm nó dừng.

| Việc | Lệnh |
|---|---|
| Xem trực tiếp | `tmux attach -t gcids`, thoát ra mà để chương trình vẫn chạy: `Ctrl-b` rồi `d` |
| Xem tiến độ | `bash run_all.sh status` |
| **Nhường GPU** (dừng sạch sau lượt đang chạy) | `bash run_all.sh stop` |
| Chạy tiếp | `bash run_all.sh` |
| Thêm GPU 1 khi đồng nghiệp dùng xong | `bash run_all.sh add-gpu 1` |
| Dừng khẩn cấp (mất tối đa lượt đang chạy) | `bash run_all.sh kill` |
| Phân tích và đóng gói ngay | `bash run_all.sh report` |

Ở chế độ `--gpus auto` (mặc định), chương trình chỉ dùng GPU có dưới 2 GB bộ nhớ đang dùng và dưới 30 % tải. Nếu không có GPU nào rảnh, nó chờ và kiểm tra lại sau mỗi 5 phút.

## 3. Gửi kết quả cho tôi

Chương trình tự phân tích và đóng gói **6 giờ một lần** trong lúc chạy, và một lần nữa khi chạy xong. File zip nằm ở `runs/round2_4090_results_<ngày>_<giờ>.zip`; chương trình chỉ giữ 3 bản mới nhất. Bạn gửi cho tôi **bản mới nhất**.

File zip gồm:
- kết quả thô;
- log;
- `analysis/report_round2.md` (báo cáo H1–H8);
- `analysis/numbers_round2.json`.

Nếu có lỗi, bạn gửi tôi `runs/run_all.log` và `runs/data_check.txt`.

## 4. Thứ tự ưu tiên và ước lượng thời gian

| Nhóm | Nội dung | Số lượt chạy |
|---|---|---|
| E3 | thiếu nhãn (1 %, 5 %, 20 %) trên NSL-KDD và UNSW-NB15, 14 phương pháp | 840 |
| E1 | diffusion (C2-DDPM) và các đối chứng chạy cùng máy | 120 |
| E2 | augmentation sinh không dùng nhãn | 100 |
| E6 | CIC-IDS2017, 18 phương pháp | 180 |
| E7 | cross-dataset, 4 hướng có CIC-IDS2017 | 400 |
| E4 | ngân sách huấn luyện đầy đủ | 200 |
| E5 | độ nhạy siêu tham số (NSL-KDD, 5 seed) | 180 |
| E8 | thiếu nhãn trên CIC-IDS2017 | 160 |

Ước lượng thô dựa trên thời gian chạy trên Kaggle T4: khoảng **2–4 ngày với một GPU 4090**, và khoảng một nửa nếu dùng cả hai GPU. Thời gian thực tế xem bằng `bash run_all.sh status`.

Nếu thời gian có hạn, bạn có thể chỉ chạy các nhóm quan trọng nhất:

```bash
bash run_all.sh --groups "e3_scarce e1_ddpm e2_labelfree e6_cic e7_cross"
```

## 5. Lưu ý

- **Không xóa thư mục `runs/`.** Thư mục này chứa kết quả, cache của các bộ sinh và checkpoint của DDPM.
- Mỗi worker dùng khoảng 1–3 GB VRAM. Lần đầu nạp CIC-IDS2017 cần khoảng 8–12 GB RAM; bản đã làm sạch được cache để những lần sau nạp nhanh.
- Nếu PyTorch không nhận GPU vì driver cũ hơn 570, chạy `TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/setup_4090.sh`, rồi chạy lại `bash run_all.sh`.
- Một nhóm lượt chạy (chunk) lỗi 2 lần thì bị bỏ qua và được liệt kê trong `status`. Thử lại bằng `python -m gcids.queue run --plan plans/round2_4090.yaml --gpus 0 --retry-failed`.
