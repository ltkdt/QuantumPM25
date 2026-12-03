# Paper figures kit: lưu đủ CSV để vẽ lại

## Bản mới: mỗi hình chỉ cần MỘT CSV

Mỗi CSV hình chính có cột `_FigureSpec`. Ô đầu tiên của cột này chứa JSON cấu hình vẽ; các hàng vẫn chứa đầy đủ dữ liệu. Vì vậy không cần JSON rời hoặc thư mục `replot_inputs/` khi dùng `redraw_csv.py`.

Vẽ lại bất kỳ hình nào bằng đúng một CSV:

```bash
python redraw_csv.py paper_figures_fullcsv/fig09_scatter_test.csv --out scatter_redrawn
```

Vẽ lại mọi hình từ một thư mục chỉ chứa 11 CSV:

```bash
python redraw_csv.py folder_only_csv --out all_redrawn
```

Giữ cột `_FigureSpec` khi chép/chỉnh sửa CSV. Không đổi số hàng trừ khi cũng cập nhật trường `rows` trong cấu hình. Cấu hình màu/font/kích thước/DPI nằm ngay trong CSV. JSON rời và bundle bên dưới vẫn được xuất để tương thích, nhưng không bắt buộc cho hai lệnh trên.

Không huấn luyện lại. Cần chạy lại `make_paper_figures.py` một lần để xuất CSV theo định dạng mới từ results hiện có; CSV cũ không tự bổ sung được dữ liệu/cấu hình còn thiếu.

Đặt các script trong gói (gồm `redraw_csv.py`) và `combined_data.csv` cạnh `pipeline.py`, `results/`, `results_L6_10/` trong dự án hiện tại. Không cần thay đổi code huấn luyện.

## Tạo hình và xuất dữ liệu đầy đủ

```bash
python make_paper_figures.py --results results results_L6_10 --model AmpVQC-L7 --ratio 0.7 --out paper_figures_fullcsv
```

Đầu vào như bản cũ: `metrics.csv`, `predictions.csv`, `training_curves.csv`. Model phải có mặt ở đúng ratio. Tên và thứ tự hình được giữ. Dùng thư mục `--out` mới/rỗng để tránh lẫn ảnh cũ.

Mỗi hình có:

- `figXX_*.png`: ảnh 300 dpi mặc định.
- `figXX_*.pdf`: ảnh vector.
- `figXX_*.csv`: toàn bộ dữ liệu điểm/chuỗi/phân bố được vẽ, không chỉ chỉ số tổng hợp.
- `figXX_*.json`: model, ratio, kích thước ảnh, DPI, palette, rcParams, tiêu đề, giới hạn/tick trục và thông số các đường.
- `*_summary.csv`: bảng tổng hợp riêng cho fig02, fig03, fig07, fig09.

CSV chứa số liệu dựng biểu đồ, không phải pixel ảnh. CSV lưu 17 chữ số có nghĩa, không làm tròn theo nhãn ảnh.

## Vẽ lại toàn bộ từ bộ CSV đã xuất

Không cần dữ liệu gốc, results hoặc PyTorch. Giữ cả thư mục output, gồm `replot_inputs/` và `export_config.json`:

```bash
python redraw_figures.py paper_figures_fullcsv --out paper_figures_redrawn
```

Hoặc:

```bash
python make_paper_figures.py --redraw paper_figures_fullcsv --out paper_figures_redrawn
```

Chỉ xuất lại một hình từ bộ dữ liệu đã lưu:

```bash
python redraw_figures.py paper_figures_fullcsv --figure fig09_scatter_test --out scatter_from_bundle
```

`--redraw` dùng CSV trong `replot_inputs/`, cùng cấu hình đã lưu; không đọc results gốc. Muốn thay đổi dữ liệu cho cả bộ hình, sửa CSV tương ứng trong `replot_inputs/` rồi vẽ lại. CSV riêng từng hình phục vụ chỉnh sửa bằng Python, Origin, R, MATLAB hoặc công cụ khác.

## Vẽ scatter trực tiếp từ một CSV

Không cần cả thư mục bundle:

```bash
python redraw_scatter_csv.py paper_figures_fullcsv/fig09_scatter_test.csv --out scatter_from_csv
```

Nếu JSON cùng tên nằm cạnh CSV, script dùng style đã lưu. Nếu không có JSON, vẫn vẽ được bằng style mặc định. MAE và Corr được tính lại từ các điểm; chỉnh Ref/Prediction sẽ cập nhật nhãn. Script từ chối CSV tổng hợp cũ vì không có tọa độ.

## CSV chính của từng hình

| Hình | Dữ liệu lưu trong CSV |
|---|---|
| fig01_timeseries_raw | Date, Ref, S1–S4; ratio/vạch test có trong cấu hình |
| fig02_scatter_raw | Mỗi điểm Date, Sensor, Ref, Raw; slope, intercept, r theo sensor |
| fig03_error_raw | Từng mẫu Date, Sensor, Ref, Raw, Error, AbsError, Hour, RefBinMid; mean theo bin/giờ |
| fig04_leak_vs_fixed | MAE của ba chuỗi cột theo sensor; giá trị bài gốc là số tổng hợp nhập sẵn |
| fig05_mae_bars | MAE từng phương pháp/sensor, bảng rộng |
| fig06_timeseries_test | Timestamp, Ref/Prediction của Raw, Hybrid và model được chọn |
| fig07_error_before_after | Mọi mẫu Ref/Prediction/Error/AbsError cho violin; RefBinMid và mean theo bin cho đường phía dưới |
| fig08_mae_vs_layers | Mỗi L và chỉ số; cả Hybrid và MLP cho baseline; CurveType phân biệt đường |
| fig09_scatter_test | Tất cả tọa độ Ref/Prediction, Date, Sensor, Method, Error, AbsError và MAE/Corr/Bias dùng cho nhãn |
| fig10_training_curve | Toàn bộ epoch và các giá trị trainer ghi lại cho model |
| fig11_stability_ratio | MAE trung bình sensor theo model và ratio, đúng các đường đã vẽ |

`replot_inputs/` giữ toàn bộ CSV nguồn sau bước ghép; `export_config.json` giữ tham số và phiên bản thư viện; `figure_index.csv` liệt kê hình; `manifest.json` lưu hash CSV dùng để replay. Độ giống hình ở mức pixel phụ thuộc phiên bản matplotlib, font và môi trường render.

## Giới hạn

- CSV tổng hợp cũ không khôi phục được các điểm đã mất. Chạy script mới trên predictions/curves đang có; không cần huấn luyện lại nếu đủ dữ liệu.
- Thiếu predictions thì không có fig06/07/09. Thiếu curves của model thì không có fig10. Không tạo dữ liệu giả.
- Gói chỉ sửa xuất dữ liệu/vẽ lại, không sửa huấn luyện hoặc xác nhận nhãn audit trong code gốc. Fig04 giữ tên/nhãn bản được cung cấp; không coi đây là chứng minh độc lập về leakage của bài tham khảo.
- L7 là cấu hình chỉ định; biểu đồ test theo L không chứng minh L7 được chọn bằng validation.

## Kiểm thử

```bash
python test_full_csv_export.py
```

Dùng dữ liệu tổng hợp trong thư mục tạm để kiểm tra đủ 11 hình, CSV điểm/phân bố/baseline, vẽ lại sau khi xóa results gốc và scatter từ một CSV. Dữ liệu kiểm thử không phải kết quả bài báo.
