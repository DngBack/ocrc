# Hình ảnh xuất cho paper (`export_paper_figures.py`)

Tên file: `{loại}_{experiment}__{method}.png` trong `paper_assets/figures/` (hoặc `--out_dir` bạn chỉ định).

- **experiment**: thư mục run (vd. `synthetic_default_seed0`, `cifar10c_proxy_seed1`, `electricity_default_seed2`, `synthetic_selection_stress`).
- **method**: `naive`, `window`, `strict`, `weighted`, `weighted_monitor`, `oracle_regime`, `aci_style`, `no_selection`.

**Gợi ý:** Trong paper nên ưu tiên các run có hậu tố `_seed{k}` cho khớp với `aggregated_by_seed.csv`; tránh lẫn với thư mục cũ `synthetic_default` (một seed) nếu không còn dùng.

---

## 1. `rolling_risk_regime_{exp}__{method}.png`

| Mục | Mô tả |
|-----|--------|
| **Nội dung** | Selective risk **lăn** theo thời gian (trung bình loss trên các bước được accept trong cửa sổ gần đây), đường ngang **α**, nền **tô theo `regime_id`**. |
| **Thể hiện** | Risk có bám mục tiêu α không; đổi **regime/shift** có làm risk nhảy không; method nào ổn định sau drift. |
| **Dùng trong paper** | **Figure chính** (main): 1 benchmark + 3–4 method (vd. naive vs window vs weighted vs weighted_monitor). Appendix: thêm seed khác hoặc benchmark khác (CIFAR / Electricity). |

---

## 2. `acceptance_ma_regime_{exp}__{method}.png`

| Mục | Mô tả |
|-----|--------|
| **Nội dung** | **Moving average** của quyết định accept (0/1), nền theo regime. |
| **Thể hiện** | Tỉ lệ **abstain vs predict** theo thời gian; phản ứng với đổi regime / scheduler ηₜ. |
| **Dùng trong paper** | Đặt **cạnh** rolling risk (2 panel hoặc 2 cột) để nói **risk–coverage / acceptance tradeoff** theo thời gian; hoặc appendix nếu main chỉ dùng bảng acceptance. |

---

## 3. `subset_ess_{exp}__{method}.png`

| Mục | Mô tả |
|-----|--------|
| **Nội dung** | Trên các bước **accepted**: **subset size** (|Iₜ|) và **ESS** (effective sample size) theo thời gian, nền regime. |
| **Thể hiện** | **Validity vs efficiency**: subset nhỏ / ESS thấp ↔ conservative hoặc ít điểm hiệu dụng; so strict vs window vs weighted vs naive. |
| **Dùng trong paper** | **Figure riêng** cho contribution **calibration subset** (khớp bảng `subset_calibration_stats.csv` và mục regime/subset trong draft experiments). |

---

## 4. `frontier_{exp}__{method}.png`

| Mục | Mô tả |
|-----|--------|
| **Nội dung** | Trục x: **tỉ lệ accept (ảo)** khi quét ngưỡng trên `selector_score` đã log; trục y: **generalized risk (ảo)** tương ứng (post-hoc trên cùng stream). |
| **Thể hiện** | **Risk–acceptance frontier** ở nhiều operating point; tinh thần gần **AUGRC / đánh giá đa ngưỡng** (bổ sung cho một η cố định khi chạy). |
| **Dùng trong paper** | **Figure chính** so nhiều method (overlay hoặc nhiều panel). **Caption:** đây là sweep **post-hoc** trên score đã ghi, không thay thế luồng điều khiển online. |

---

## 5. `alarm_timeline_{exp}__{method}.png` *(chỉ khi có alarm)*

| Mục | Mô tả |
|-----|--------|
| **Nội dung** | Hai panel: **regime_id** theo t; cờ **alarm** (0/1). Chỉ sinh khi log có ít nhất một bước `alarm` bật (thường **`weighted_monitor`**). |
| **Thể hiện** | Monitor / martingale có **kích hoạt** quanh thời điểm shift hoặc risk cao; liên hệ **safe mode** (có thể kèm phân tích cột `safe_mode` trong CSV). |
| **Dùng trong paper** | **Figure hệ thống / drift**: 1 ví dụ rõ (synthetic hoặc electricity). Các method không có file này → không ép vào main (đúng với baseline không monitor). |

---

## Bảng tra nhanh: loại hình → mục paper

| Pattern | Mục paper |
|---------|-----------|
| `rolling_risk_regime_*` | Control selective risk, failure naive, recovery sau shift |
| `acceptance_ma_regime_*` | Tradeoff acceptance vs thời gian, hành vi selector |
| `subset_ess_*` | Contribution subset calibration + ESS |
| `frontier_*` | So utility–risk đa ngưỡng; liên hệ AUGRC trong bảng |
| `alarm_timeline_*` | Monitor + shift (chủ yếu weighted_monitor) |

---

## Sinh lại hình

```bash
python scripts/export_paper_figures.py --input_dir outputs --out_dir paper_assets/figures --alpha 0.1
```

Tham chiếu thêm: [EXPERIMENTAL_SECTION_DRAFT.md](EXPERIMENTAL_SECTION_DRAFT.md), [README.md](../README.md).
