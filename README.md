# PM2.5 Quantum calibration (leak-free) – AmpVQC

## Cài đặt (môi trường conda có sẵn PyTorch)
    python -m pip install numpy pandas scipy scikit-learn PyWavelets matplotlib

## Chạy
    python main_paper_leakfixed.py        # Bảng 4 bài báo, chỉ sửa leak (70/30)
    python run_experiments.py             # tất cả model, 7 tỉ lệ chia, AmpVQC L=1..5, 1 seed
    python make_figures.py                # vẽ hình từ results/ -> results/figures/*.png|pdf

Tuỳ chọn:
    python run_experiments.py --ratios 0.7            # chỉ 70/30
    python run_experiments.py --layers 1 2 3 4 5      # số lớp AmpVQC
    python run_experiments.py --seed 0 --out results  # seed, thư mục kết quả
    nohup python run_experiments.py > run_log.txt 2>&1 &   # chạy nền

## Giao thức (không leak)
- Mỗi tỉ lệ r ∈ {0.7 (chính), 0.3, 0.4, 0.5, 0.6, 0.8, 0.9}: train = r đầu chuỗi, test = phần còn lại (1 lần cắt, 1 seed).
- Validation = 20% cuối của train: chỉ dùng cho early stopping và chọn L ("AmpVQC (val-selected L)").
- Offset/scale, trust, chuẩn hoá, Hybrid, mọi model: fit trên train. Ref của test chỉ dùng để tính metric.
- Đặc trưng test: chỉ cột cảm biến + 23 dòng cuối train làm lịch sử.

## Model
- Bài báo: Uncalibrated, OffsetScale, LinearRegression, RandomForest, GradientBoosting, SVR, Hybrid (leak-fixed).
- Đối chứng: BR-only (BayesianRidge trên 20 đặc trưng), MLP (20-32-15-1).
- Đề xuất: AmpVQC-L1..L5: 20 đặc trưng -> Linear(20,32) -> mã hoá biên độ 5 qubit
  -> L lớp [RY + vòng CNOT] -> <Z>(5) + <ZZ>(10) -> head tuyến tính -> phần dư; ŷ = v + ê.

## Kết quả (results/)
- metrics.csv: MAE, RMSE, Corr, Bias, R2, NRMSE, NormBias, MedAE, P95AE, MAE_reduction_vs_raw_% cho (ratio, sensor, method)
- dm_tests.csv: kiểm định Diebold–Mariano AmpVQC vs Hybrid/MLP/BR-only/SVR
- predictions.csv: dự đoán test (vẽ chuỗi thời gian, scatter, phân bố sai số)
- training_curves.csv, model_info.csv (tham số, epoch tốt nhất, thời gian), calibration.json (offset, scale, trust)
- Log in ra: bảng MAE/RMSE/Corr/Bias/R2/giảm-so-với-thô (70/30), bảng ổn định theo tỉ lệ, hạng trung bình, DM, L được chọn.


conda activate pytorch_py3.14
cd /home/sparc/workdir/sonnguyen/PM25Quantum

cd /home/sparc/workdir/sonnguyen/PM25Quantum
ls run_experiments.py      # phải có file này
python run_experiments.py


python run_experiments.py --ratios 0.7 --layers 6 7 8 9 10 --out results_L10_70

## Hình (results/figures/)
fig01 chuỗi thô | fig02 scatter thô | fig03 đặc tính sai số thô | fig04 MAE theo model |
fig05 chuỗi test đã hiệu chỉnh | fig06 sai số trước/sau | fig07 MAE theo số lớp |
fig08 ổn định theo tỉ lệ chia | fig09 đường cong validation | fig10 scatter test
