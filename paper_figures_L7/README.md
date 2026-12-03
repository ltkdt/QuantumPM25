# Xuất hình bài báo: L7, train/test 70/30

Giải nén, đặt thư mục `paper_figures_L7` cạnh `pipeline.py`, `run_experiments.py`, `combined_data.csv` trong dự án PM25Quantum hiện tại.

```text
PM25Quantum/
  pipeline.py
  run_experiments.py
  combined_data.csv
  results/
  paper_figures_L7/
    plot.py
    config.json
    requirements.txt
    README.md
    __init__.py
```

Gói chỉ đọc kết quả và vẽ hình. Không sửa model, cách chia dữ liệu, tiền xử lý hay các vấn đề validation của code hiện tại. Dùng pandas, numpy, matplotlib; không cần PyTorch để **vẽ**.

Thư mục `example_metrics_only/` kèm 3 hình thực tế đã vẽ từ hai CSV bạn gửi: so sánh MAE tất cả model/L1–L10, độ nhạy số lớp và dữ liệu thô với ranh giới train/test. Năm hình cần predictions/curves được ghi rõ là chưa có dữ liệu. Không có kết quả tổng hợp giả trong thư mục ví dụ.

## 1. Đã có đầy đủ kết quả L7

Chạy từ thư mục dự án:

```bash
python paper_figures_L7/plot.py --results results --out paper_L7_70
```

Mặc định: `ratio=0.7`, model chính xác `AmpVQC-L7`, bốn sensor S1–S4. Không thay thế bằng `AmpVQC (val-selected L)`.

Thư mục `results` có thể chứa:

- `metrics.csv`: ratio, Sensor, Method, MAE, RMSE, Corr, Bias, NRMSE; các chỉ số còn lại được giữ nếu có.
- `predictions.csv`: ratio, Date, Ref, Sensor, Method, Prediction.
- `training_curves.csv`: ratio, Sensor, model, epoch, train_mse, val_mae; giữ thêm val_mae_std nếu có.

File predictions/curves là tùy chọn. Thiếu file nào, gói vẫn vẽ các hình đủ dữ liệu và ghi hình bị bỏ qua trong manifest; không dựng dữ liệu giả. Các file tồn tại nhưng lỗi schema hoặc mâu thuẫn số liệu sẽ báo lỗi.

Nếu thiếu thư viện vẽ trong môi trường của bạn:

```bash
python -m pip install -r paper_figures_L7/requirements.txt
```

## 2. Chưa có predictions và curves của L7

Code `run_experiments.py` đã có sẵn chức năng lưu hai file này. Chạy lại với đúng cấu hình, dùng thư mục kết quả MỚI:

```bash
python run_experiments.py --ratios 0.7 --layers 7 --seed 0 --out results_L7_70
python paper_figures_L7/plot.py --results results_L7_70 --out paper_L7_70
```

Để phân tích đủ L1–L10 và có toàn bộ đường cong:

```bash
python run_experiments.py --ratios 0.7 --layers 1 2 3 4 5 6 7 8 9 10 --seed 0 --out results_L1_L10_70
python paper_figures_L7/plot.py --results results_L1_L10_70 --all-depths --out paper_L1_L10_70
```

Lệnh trên sử dụng **quy trình huấn luyện hiện tại**, không phải bản sửa leakage/validation. Không tự nhận kết quả chạy lại sẽ giống hệt CSV cũ trên môi trường khác. Không lựa chọn L theo test MAE để báo cáo như lựa chọn bằng validation.

## 3. Gộp hai bảng metrics đã có

```bash
python paper_figures_L7/plot.py --metrics metrics.csv "metrics(1).csv" --all-depths --out paper_metrics_only
```

Hai bảng hiện có chứa L6–L10 và L1–L5 tại ratio 0.7. Các baseline trùng chỉ được gộp khi đồng nhất số liệu. Dòng `AmpVQC (val-selected L)` bị loại khỏi phần gộp vì hai phạm vi tìm kiếm khác nhau. Các L cố định vẫn được giữ đầy đủ.

Nếu kết quả được chia thành hai thư mục:

```bash
python paper_figures_L7/plot.py --results results_L1_L5 results_L6_L10 --all-depths --out paper_combined
```

Các dòng trùng phải khớp; nếu khác, hãy dùng kết quả từ cùng một lần chạy. Gói kiểm tra MAE/RMSE/Corr/Bias và các chỉ số có sẵn so với predictions. Không dùng `--metrics` của lần chạy cũ với `--predictions` của lần chạy mới khi chỉ số không khớp.

## 4. Tự động vẽ sau khi chạy thí nghiệm

Thêm đoạn này vào **cuối hàm `main()`** của `run_experiments.py`, sau khi tất cả CSV đã lưu:

```python
from paper_figures_L7.plot import run as export_paper_figures
export_paper_figures([
    '--results', a.out,
    '--layer', '7',
    '--ratio', '0.7',
    '--out', a.out + '_paper_L7_70',
])
```

Lệnh thí nghiệm cần có `--ratios 0.7` và `--layers` chứa `7`. Thư mục output phải mới/rỗng; chọn tên khác để giữ kết quả cũ.

## 5. Đầu ra và cách vẽ lại

```text
paper_L7_70/
  fig01_model_mae.png / .pdf
  fig02_test_timeseries.png / .pdf
  fig03_error_distribution.png / .pdf
  fig04_error_by_concentration.png / .pdf
  fig05_test_scatter.png / .pdf
  fig06_depth_sensitivity.png / .pdf
  fig07_training_curves.png / .pdf
  fig08_raw_context.png / .pdf        # nếu có combined_data.csv
  data/
    metrics_input.csv                # ảnh chụp dữ liệu đầu vào, số đầy đủ
    predictions_input.csv           # nếu có
    curves_input.csv                # nếu có
    raw_input.csv                   # nếu có
    metrics_all.csv
    metrics_selected_depth.csv
    metrics_macro_mean.csv
    metrics_recomputed.csv          # nếu có predictions
    test_errors.csv                 # từng timestamp: Ref, Prediction, sai số
    error_distribution_summary.csv  # n, mean, Q1, median, Q3, P95
    concentration_summary.csv       # biên bin, tâm bin, n, MAE, Bias, RMSE
    training_selected_depth.csv
  config_used.json
  manifest.json
  captions.txt
  REDRAW.txt
```

Mỗi hình là một file riêng. PNG mặc định 300 dpi, PDF vector. Các CSV lưu độ chính xác 17 chữ số có nghĩa, không làm tròn theo số hiển thị trên ảnh.

`config_used.json` lưu L, ratio, sensor, model hiển thị, màu, font, kích thước hình, độ dày đường, kích thước/độ trong suốt điểm, biên nồng độ và định dạng xuất. `manifest.json` lưu định nghĩa metric, phiên bản thư viện, hash nguồn, danh sách dữ liệu dùng cho từng hình và cảnh báo. Không báo p-value hoặc CI nếu chưa tính từ dữ liệu thích hợp.

Vẽ lại từ dữ liệu đã xuất, không cần CSV gốc hoặc huấn luyện lại:

```bash
python paper_figures_L7/plot.py --bundle paper_L7_70 --out paper_L7_70_redrawn
```

Muốn đổi màu/font/bin: sửa `paper_L7_70/config_used.json`, sau đó chạy lệnh trên với thư mục output mới. Muốn đổi L/ratio thì nguồn bundle phải có dữ liệu tương ứng; không thể đổi ratio chỉ bằng sửa nhãn.

### Định nghĩa và cách đọc

- Error = Prediction - Ref. MAE, RMSE và Bias có đơn vị µg/m³ nếu dữ liệu nguồn có đơn vị đó.
- NRMSE = RMSE / mean(Ref) × 100%; không dùng khoảng max-min.
- Macro mean = trung bình không trọng số của chỉ số qua sensor; không phải pooled RMSE hoặc pooled R².
- Boxplot dùng whisker 1.5 IQR và giữ outlier. Phân bố sai số dùng toàn bộ mẫu test.
- Khoảng nồng độ là [0,3], (3,5], …, (15,30], có n cho từng khoảng; điểm ngoài biên được cảnh báo và vẫn giữ trong CSV.
- Train MSE chuẩn hóa và validation MAE theo đơn vị gốc nằm trên hai hàng riêng. Không vẽ hai đại lượng khác thang đo lên cùng một trục loss.
- Hình độ sâu chỉ hiển thị các L thực sự có trong dữ liệu, không nội suy L thiếu.
- Hybrid trong chú thích hình là implementation được cung cấp, không phải tuyên bố đã tái lập đúng toàn bộ kết quả bài gốc.

## Kiểm tra gói

```bash
python paper_figures_L7/test_export.py
```

Kiểm tra dùng dữ liệu tổng hợp trong thư mục tạm để xác minh xuất/vẽ lại, xử lý dữ liệu thiếu và từ chối số liệu mâu thuẫn. Đây không phải kết quả khoa học và không được dùng làm hình bài báo.
