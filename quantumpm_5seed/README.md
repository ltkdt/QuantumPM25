# QuantumPM: 5 seed, 5 biến thể VQC, L = 1–10

Gói bổ sung cho thư mục hiện có `pipeline.py`, `paper_features.py`,
`combined_data.csv`. Không ghi đè/sửa code hiện tại. Gói có feature builder
riêng để giữ nguyên thứ tự 20 features của pipeline đã cung cấp.

## 1. Chạy trên máy của bạn

Giải nén để có cấu trúc:

```text
PM25Quantum/
  pipeline.py
  combined_data.csv
  quantumpm_5seed/
    run_sweep.py
    ...
```

Trong terminal đã kích hoạt `pytorch_py3.14`, đứng tại thư mục PM25Quantum:

```bash
python quantumpm_5seed/run_sweep.py \
  --data combined_data.csv \
  --out results_5seed \
  --seeds 0 1 2 3 4 \
  --layers 1 2 3 4 5 6 7 8 9 10 \
  --epochs 400 --bootstrap 2000 --resume
```

Hoặc `bash quantumpm_5seed/run_all.sh`. Giữ môi trường Torch hiện có;
nếu thiếu thư viện khác: `python -m pip install numpy pandas scipy scikit-learn matplotlib joblib`.
Không cần PennyLane, Qiskit, Jinja2 hoặc PyWavelets.

Mặc định: **1.000 lần fit VQC** = 5 seed × 4 sensor × 5 biến thể × 10 L,
cộng 260 job baseline (có các đối chứng xác định không đổi theo seed).
Mỗi neural model chạy tối đa 400 epoch, full batch, Adam lr=0.01,
weight_decay=0.001, kiểm tra validation mỗi 5 epoch và epoch cuối.
Không dự đoán thời gian hoàn thành; xem thời gian thực tế trong log.

Chạy nền trên Linux:

```bash
nohup python -u quantumpm_5seed/run_sweep.py \
  --data combined_data.csv --out results_5seed --resume \
  > results_5seed.log 2>&1 &
tail -f results_5seed.log
```

`--resume` bỏ qua job đã lưu xong. Nếu thay dữ liệu, cấu hình hoặc source,
chọn `--out` mới; code chặn trộn kết quả không đồng nhất.
Job dở sẽ được train lại từ đầu, job hoàn chỉnh được giữ.

Kiểm tra nhanh cài đặt trước khi chạy dài (không dùng kết quả này cho bài):

```bash
python quantumpm_5seed/run_sweep.py --data combined_data.csv \
  --out results_smoke --seeds 0 --layers 1 2 --epochs 5 \
  --bootstrap 100 --baselines MLP Hybrid-causal20 BR-only
```

## 2. Các biến thể

| ID CLI | Tên lưu | Một lớp | Readout | Tham số tại L |
|---|---|---|---|---|
| ry | AmpVQC-L{L} | RY trên 5 qubit → CNOT ring | 5 Z + 10 ZZ | 688+5L |
| no_cnot | AmpVQC-NoCNOT-L{L} | RY; bỏ CNOT | 5 Z + 10 ZZ | 688+5L |
| z_only | AmpVQC-Zonly-L{L} | RY → CNOT ring | chỉ 5 Z | 678+5L |
| ry_rz | AmpVQC-RYRZ-L{L} | mỗi qubit: RY rồi RZ → CNOT ring | 5 Z + 10 ZZ | 688+10L |
| rz_only | AmpVQC-RZonly-L{L} | chỉ RZ → CNOT ring | 5 Z + 10 ZZ | 688+5L |

Projection luôn là Linear(20,32) có bias; chuẩn hóa L2; amplitude encoding
5 qubit; head có bias. RY/RZ mô phỏng statevector chính xác với float64/
complex128; không có shot noise. Qubit 0 là bit cao nhất. CNOT thực hiện
0→1, 1→2, 2→3, 3→4, 4→0. Không thêm No-circuit hoặc Fixed-circuit ngoài
các biến thể được yêu cầu.

**Diễn giải quan trọng:**

* RZ-only: RZ chỉ thay phase, CNOT chỉ hoán vị amplitudes. Với readout Z/ZZ,
  các góc RZ không thay đầu ra và gradient dữ liệu theo góc ~0. Đây là đối
  chứng; dù lift/head còn học được, không diễn giải thành góc RZ học hiệu quả.
* RY+RZ: các RZ ở lớp cuối cũng không ảnh hưởng readout Z/ZZ; ở lớp trước,
  phase có thể ảnh hưởng xác suất sau các RY tiếp theo. L=1 có thể trùng RY.
* No-CNOT không có nghĩa trạng thái không rối: amplitude encoding có thể
  đã tạo rối. RY liên tiếp cùng trục gộp thành 5 góc tổng, nên L lớp chứa
  tham số dư thừa. Giữ mọi L theo yêu cầu để khảo sát cả tối ưu hóa.
* `EffectiveCircuitAngles` loại các dư thừa nêu trên, là giới hạn trên theo
  cấu trúc, không phải chứng minh mọi góc còn lại độc lập/identifiable.

## 3. Baselines

* Uncalibrated, OffsetScale.
* LinearRegression, RandomForest, GradientBoosting, SVR: [raw sensor, hour],
  mục tiêu reference, giữ nhóm so sánh với phương pháp trước.
* BR-only, Ridge-20, RF-20, GB-20, SVR-20: cùng 20 standardized features,
  cùng mục tiêu residual chuẩn hóa và cùng fitting subset như VQC.
* MLP: 20–32–15–1, tanh, 1183 tham số; cùng loss/Adam/checkpoint như VQC.
* **Hybrid-causal20**: GB trust-adaptive dự đoán reference, blended với
  corrected reading theo công thức Hybrid gốc, nhưng dùng 20 features causal.
  Đây là **bản thích nghi causal**, KHÔNG phải tái lập nguyên xi Hybrid cũ
  tính wavelet trên toàn chuỗi. Ghi đúng tên/khác biệt trong bài.

Baseline sklearn dùng cấu hình cố định ghi trong `details.json`, chưa tune
siêu tham số. Không mô tả đây là benchmark baseline đã tối ưu. RF/GB/Hybrid
thực sự dùng random_state=seed. LR/SVR/Ridge/BR có thể trùng hoàn toàn giữa
seed; SD=0 của chúng không phải độ bất định bằng 0 trên dữ liệu mới.

Giới hạn baseline để chạy nhanh hơn, ví dụ:
`--baselines Uncalibrated OffsetScale MLP Hybrid-causal20 BR-only`.
`--baselines` không có giá trị sẽ bỏ toàn bộ baseline (chỉ chạy VQC).

## 4. Chia dữ liệu và chọn depth

Mặc định 70% đầu là outer train, 30% cuối là test. Trong outer train,
80% đầu fitting, 20% cuối validation. **Offset–scale, trust, feature scaler,
residual mean/std đều chỉ fit trên fitting subset.** Không refit trên validation.

Features giữ thứ tự code cũ: 12 Haar stats [a3,d3,d2,d1], rolling mean,
rolling sample SD, trust-weighted peer consensus, corrected value, hour,
3 Pearson correlations. Haar SD dùng ddof=0; rolling SD ddof=1. Các cửa sổ
ban đầu được rút ngắn, pad Haar bằng giá trị biên, corr=0 khi chưa đủ 24 mẫu.
Mỗi hàng feature chỉ dùng sensor hiện tại/quá khứ, không có Ref inference.
Trust giữ 4 thành phần của code đã cung cấp, được tính trên fitting:
accuracy exp(-|v-y|/2), rolling stability, correlation của first differences,
và agreement với consensus 3 peers + training Ref. Trust chặn trong [0.2,1].

Window là **24 quan sát**, không nhất thiết 24 giờ đồng hồ nếu thiếu timestamp;
khoảng trống được ghi trong protocol.json, không nội suy bằng dữ liệu tương lai.

Sau khi đủ job: chọn **một L chung cho mỗi biến thể**, tối thiểu mean validation
MAE qua cả các sensor và seed đã cấu hình; hòa chọn L nhỏ hơn. Không chọn L
bằng test và không chọn seed tốt nhất. Tất cả kết quả test L1–10 vẫn được lưu,
nhưng hình test-depth được ghi rõ exploratory. Đã xem test từ những lần chạy
trước thì việc chạy lại không biến nó thành test hoàn toàn chưa từng xem.

Kết quả mới **không được kỳ vọng trùng** kết quả trước vì tiền xử lý/Hybrid
đã được sửa. Không gộp mean/std mới với metrics cũ.

## 5. Lưu đầy đủ, không chỉ summary

```text
results_5seed/
  manifest.json                  # args, hash data/source, package versions
  protocol.json                  # split counts, timestamp gaps
  input_data.csv                 # snapshot input
  source_snapshot/               # source cho đúng lần chạy
  calibration.csv                # affine coefficients + trust components
  preprocessing/S1/
    features.csv                 # từng hàng, 20 raw + 20 scaled features
    scaler_residual.json         # mean/scale từng feature, mu_e/sigma_e
  jobs/S1/seed_0/AmpVQC-L7/
    predictions.csv              # TOÀN BỘ fit/validation/test, từng điểm
    metrics.csv                  # metrics riêng cho 3 subset
    training_curves.csv           # train/validation loss và MAE, gradient góc
    checkpoint.pt                # best neural state_dict
    estimator.joblib             # thay checkpoint với baseline sklearn
    details.json                 # params, best epoch, runtime, hyperparameters
    done.json                    # chỉ ghi sau khi mọi output lưu xong
  predictions.csv                # gộp mọi job, mọi subset
  predictions_test.csv           # gộp chỉ test
  metrics.csv                    # gộp 3 subset
  metrics_test.csv
  metrics_validation.csv
  training_curves.csv
  selected_depths.csv            # một L chung/variant, chỉ chọn từ validation
  by_seed/seed_0/                # metrics/predictions/test, curves riêng seed
  tables/
    metrics_all_depths_mean_std.csv
    metrics_selected_mean_std.csv
    significance_p_q_ci.csv
    significance_selected.csv
    concentration_metrics_by_seed.csv
    computational_cost.csv
    table_test.tex
    table_validation.tex
    table_significance.tex
  reports/
    plot_settings.json
    report_notes.json
    figure_data/fig*.csv          # dữ liệu đầy đủ cho chính từng hình
    figures/fig*.png,pdf,svg
```

CSV dự đoán có Date, Row, Sensor, seed, Method, Variant, L, ratio, Split,
Ref, Raw, Corrected, Prediction, Residual_true, Residual_pred, AbsError,
SquaredError. Không downsample scatter/time-series. Không chỉ lưu MAE/r.
Checkpoints số phức của RYRZ/RZ-only được giữ đầy đủ. Dung lượng output có
thể lớn vì lưu 1.000 mô hình và mọi dự đoán; lưu vào ổ còn đủ chỗ.

## 6. p-value, q-value và khoảng tin cậy

* So sánh từng VQC với MLP và Hybrid-causal20. Biến thể còn được so với
  VQC RY gốc cùng L trong sweep, và RY với L riêng được chọn bằng validation
  trong bảng selected. Không có tự so sánh một model với chính nó.
* Tại mỗi timestamp tính absolute error từng seed, lấy mean qua seed, rồi
  lấy chênh lệch `loss_method - loss_comparator`.
* `delta_MAE < 0`: method ở cột Method có MAE thấp hơn Comparator.
* DM-HAC hai phía dùng Newey–West/Bartlett variance, bandwidth tự động
  floor(4*(N/100)^(2/9)), finite-sample adjustment h=1; lưu HAC_lag.
  Đây là so sánh loss calibration, không gọi nó là dự báo h bước.
* `q_BH`: p-value đã hiệu chỉnh Benjamini–Hochberg qua các kiểm định trong
  family. Hai family được công bố riêng: fixed_depth_sweep (exploratory)
  và validation_selected. Mỗi family gồm mọi comparator, sensor, biến thể
  và Macro; không chỉ hiệu chỉnh trên các kết quả thuận lợi.
* Có `p_Holm` bổ sung, phù hợp khi muốn điều chỉnh bảo thủ dưới phụ thuộc
  giữa kiểm định. BH có các giả định phụ thuộc, không là bảo đảm FDR cho
  mọi cấu trúc phụ thuộc bất kỳ.
* CI_low/CI_high: khoảng tin cậy percentile 95% từ **paired circular
  moving-block bootstrap**, mặc định block=24 quan sát, 2000 lần lặp.
  Đây là CI theo thời gian, có điều kiện trên các model đã fit, KHÔNG phải
  CI đầy đủ bao gồm bất định huấn luyện. Không nối seed thành 5N mẫu độc lập.
* Macro dùng loss trung bình 4 sensor tại cùng timestamp, nên giữ phụ thuộc
  giữa sensor. Mean/std metrics trong bảng Macro được tính qua seed sau khi
  trung bình sensor, không gộp sensor thành replicate độc lập.
* Mean ± SD dùng sample SD qua 5 seed (ddof=1); không gọi SD là confidence interval.
* **q=0.03 KHÔNG có nghĩa model đúng với xác suất 97%.** Hãy đọc đồng thời
  effect size, CI, q và p_Holm. 5 seed mô tả độ ổn định khởi tạo, không thay
  thế dataset mới. Không ép p/q xuống dưới 0.05, vẫn lưu kết quả bất lợi/NaN.

Nên kiểm tra độ nhạy block 12/24/48 bằng cách gọi make_report với --block
khác và sao lưu bảng cũ trước (make_report cập nhật bảng/ảnh trong cùng out).
Nếu có gap timestamp, block được tính theo quan sát, không theo giờ thực.

## 7. Mười loại hình

1. Validation MAE vs L, mean ± SD 5 seed, từng sensor, đủ 5 variants.
2. Test MAE vs L — exploratory, đủ variants/L.
3. Mean MAE theo model với L chọn bằng validation.
4. Scatter 2×2 original RY tại L đã chọn, dùng seed nhỏ nhất cố định;
   không chọn seed tốt nhất và không dùng ensemble để thay kết quả single-model.
5. Time-series: reference và mean dự đoán qua seed, dải ±1 SD seed, có MLP.
6. Box absolute errors từng sensor (descriptive, không dùng các điểm pooled
   này như mẫu độc lập cho kiểm định).
7. Error theo reference bands <4, 4–<10, >=10; CSV giữ toàn bộ điểm và N.
8. Validation training curves cho các selected variants và MLP, từng seed.
9. Box MAE qua 5 seed; white/black, không chấm outlier/mean marker;
   mean ghi trên box, whisker min–max.
10. Heatmap BH q-values và hướng chênh lệch; CSV có p, q, Holm, effect, CI.

Hình không có title lớn; S1–S4 đặt trong panel. PNG 400 dpi, PDF/SVG vector.
Đường 1:1 scatter giữ nhưng không có legend identity line.

## 8. Vẽ lại và tái tạo dự đoán

**Chỉ một CSV của hình là đủ vẽ lại**, không cần input data, checkpoint,
training curves ngoài, hoặc sidecar JSON. Giữ nguyên tên file fig*.csv:

```bash
python quantumpm_5seed/redraw_csv.py \
  results_5seed/reports/figure_data/fig04_selected_scatter.csv --out redrawn

python quantumpm_5seed/redraw_csv.py \
  results_5seed/reports/figure_data --out redrawn_all
```

Tổng hợp/vẽ lại toàn bộ từ job đã lưu, **không train lại, không cần Torch**:

```bash
python quantumpm_5seed/make_report.py --out results_5seed --bootstrap 2000
```

Muốn đọc một kết quả cố định như L7 dùng CSV metrics_test, lọc Variant=ry,
L=7, Sensor=S1...; dữ liệu scatter tương ứng nằm predictions_test.csv.
Hình selected có thể dùng L khác 7 khi validation chọn khác.

Khôi phục dự đoán neural từ weights + archived features:

```bash
python quantumpm_5seed/replay_neural.py --run results_5seed \
  --job jobs/S1/seed_0/AmpVQC-RYRZ-L7 --out replay.csv
```

## 9. Kiểm thử

```bash
python -m unittest discover -s quantumpm_5seed/tests -v
```

Kiểm tra statevector bằng phép nhân ma trận dense độc lập, normalization,
gradient, RZ-only bất biến, RZ cuối không quan sát được, gộp No-CNOT RY,
đếm tham số L1–10, causal windows, không dùng validation/test Ref để fit,
BH q-values và thống kê thời gian. Xem VALIDATION.md để biết phạm vi đã chạy
trong môi trường soạn gói; các lượt smoke không phải kết quả bài báo.

### Xuất hình cho bất kỳ case cố định (không train lại)

Ví dụ RYRZ, L7; scatter dùng seed0 đã chỉ định, time-series/error dùng đủ 5 seed:

```bash
python quantumpm_5seed/plot_case.py --run results_5seed \
  --variant ry_rz --L 7 --seed 0 --out case_RYRZ_L7
```

Xuất scatter, time-series, error-distribution cho **đủ 50 case** (5 biến thể ×
10 L), mỗi hình có CSV riêng, PNG/PDF/SVG:

```bash
python quantumpm_5seed/plot_case.py --run results_5seed \
  --all-cases --seed 0 --out figures_all_50_cases
```

Lệnh này sinh thêm 150 bộ hình; dự đoán toàn bộ seed đã có sẵn dù không chạy
lệnh này. Muốn scatter seed khác, đổi `--seed`. Vẽ lại từng hình case bằng
`redraw_csv.py` như các figure_data CSV thông thường.
