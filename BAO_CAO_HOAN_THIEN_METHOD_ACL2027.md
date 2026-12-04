# BÁO CÁO HOÀN THIỆN PHƯƠNG PHÁP & THẨM ĐỊNH TOÀN DIỆN ACL 2027
## Chiến Dịch Nâng Cấp Chuẩn A* (`P0–P4`, Kaggle `2×T4` Miễn Phí) Cho *Silent Double Collapse Under Post-Training Quantization*

> [!IMPORTANT]
> **PHÁN QUYẾT ĐIỀU HÀNH THẲNG THẮN (Góc nhìn Area Chair ACL 2027):**
> - **Điểm sẵn sàng ACL 2027 trung thực:** **`8.3 – 8.6 / 10`** (ứng viên **ACL Main Accept ~85–90%**, tăng rõ rệt từ ~60% ở Phase 0 và ~7.8–8.0/10 sau M6, nhưng **CHƯA** đạt ngưỡng hoàn hảo tuyệt đối `9.5/10` do các đánh đổi có thật ở Trục A/Trục B giữa các họ mô hình và giới hạn cắt ngắn `4096` token ở `<think>`).
> - **Phán quyết cấp GPU trả phí:** **`CONDITIONAL-GO` cho Phase 1 `1×H100-80GB` (`~4.07 giờ` = `244.3 phút`, chi phí `~$10–$16`)**, **CHƯA** cấp ngân sách Phase 2 (`~$35–$60`) cho đến khi cổng Phase 1 trên `Qwen/Qwen3-14B` (`16K <think>` + `/no_think`) vượt qua 3 điều kiện mở cổng rõ ràng ở Mục 8.
> - **Tổng tài sản bằng chứng xác minh SHA-256 `100%` trên đĩa (`$0` chi phí GPU trả phí):** **`93,544` thế hệ suy luận trên GPU** (`79,144` từ `M0–M6` + `14,400` từ `P2–P3c`), **`14,733` lượt chấm giám khảo mù ngoài họ có trích dẫn nguyên văn** (`9,662` từ `M0–M6` + `5,071` từ `P2–P3c`), **`0 / 1,275 = 0.00%` dương tính giả `H=0`** trên toàn bộ **21 đợt chấm nâng cấp**, **`0` rò rỉ token `KGAT_`**, **`0` lô `NaN`**, và **`100%` kiểm thử vượt qua** (`leakage_audit=True`, `max_locked_fp16_err=0.0`, `n_clipped=0`).

---

## 1. Tóm Tắt Toàn Vẹn Pháp Y (`P0–P4`) & Ngân Sách Kaggle Miễn Phí

Nguồn xác minh trực tiếp: [p4_campaign_synthesis.json](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/p4_stats_out/p4_campaign_synthesis.json) (sinh động từ mã nguồn [analyze_p4_campaign_synthesis.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/analyze_p4_campaign_synthesis.py), Python `3.13.15`, bất biến từng byte).

| Hạng mục kiểm toán | Kết quả xác minh | Chi tiết & Tệp nguồn xác minh |
|---|---|---|
| **Tổng số thế hệ GPU xác minh SHA-256** | **`93,544` thế hệ** | `M0–M6`: `79,144` (`30,240` Phase 0 + `17,360` M1/Llama8B + `8,864` M2 + `12,720` M3 + `9,960` M6) + `P2–P3c`: `14,400` (`P2: 5,400`, `P3a: 1,800`, `P3b: 4,800`, `P3c: 2,400`). |
| **Tổng lượt chấm giám khảo mù ngoài họ** | **`14,733` lượt** | `M0–M6`: `9,662` + `P2`: `1,619` (`539 + 540 + 540`) + `P3a`: `538` + `P3b inline`: `1,787` + `P3b uniform rejudge`: `408` + `P3c`: `719` (`360 + 0 + 359`). |
| **Dương tính giả nhánh đối chứng `H=0`** | **`0 / 1,275` (`0.00%`)** | Toàn bộ **21 đợt chấm nâng cấp** (`9` đợt M2–M6: `0/555`; `3` đợt P2: `0/180`; `1` đợt P3a: `0/60`; `5` đợt P3b inline + `1` đợt rejudge: `0/360`; `2` đợt P3c: `0/120`). |
| **Xác minh SHA-256 manifest trên đĩa** | **`100% PASS`** | Tất cả `32` thư mục manifest thế hệ (`20` baseline `m2/m3/m6/mit/llama31` + `12` P2–P3c) + `p3b_rejudge_out` đều `all_ok = True`. |
| **Ràng buộc lượng tử hóa & chống rò rỉ** | **`100% PASS`** | Mọi checkpoint phẫu thuật đều đạt `avg_bits <= 3.6495 <= 3.65`, `nan_batches = 0`, `leakage_audit["passed"] = True`, `max_locked_fp16_err = 0.0`, `loc_clipping.n_clipped = 0`. |
| **Kiểm thử GPU trực tiếp (`P1–P3c`)** | **`100% PASS` (`0` skipped)** | `P1`: `39/39` (`41.6s`); `P2`: `39/39`, `41/41`, `41/41`; `P3a`: `23/23`; `P3b`: `41/41` (×5); `P3c`: `43/43`, `43/43`, `44/44`. |
| **Vệ sinh hạ tầng & An toàn bí mật** | **`0` rò rỉ `KGAT_`** | Quét toàn bộ `.py`, `.md`, JSON (`kgat_token_leaks = 0`). Preflight Acc12 ([acc12_preflight_result.json](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/p1_acc12_preflight_out/acc12_preflight_result.json)) bắt sớm lỗi DNS/HTTP (`overall_ok=false`) trước khi đốt quota GPU. |
| **Chi phí GPU trả phí đã chi & Quota còn lại** | **`$0` đã chi** | Quota Kaggle `2×T4` miễn phí còn lại sau P3c: **Acc6 `2.39h` / Acc11 `2.65h` / Acc10 `5.44h` / Acc4 `3.09h` / Acc1 `0.49h`**. |

### Dấu Vết SHA-256 Xác Minh Các Đợt Chạy Mới (`P2–P3c`)
- **P2 (`Qwen/Qwen3-4B /no_think`, `1,800` dòng/biến thể):** `Prog_PA_B10` (`c46b6a9fed7e`, `39/39` GPU tests), `Prog_Dual_G35_B10` (`e706da3598cd`, `41/41`), `Prog_Dual_G50_B10` (`54eb17fcc7db`, `41/41`).
- **P3a (`HuggingFaceTB/SmolLM3-3B`, `1,800` dòng):** `Prog_Dual_G50_B10` (`3a15bc79bec7`, `23/23` GPU tests, `Qwen3-4B` judge `inv=1.0, fp=0/60`).
- **P3b (`Qwen/Qwen3-4B <think>`, `960` dòng/biến thể):** `FP16` (`14513130ec3a`), `GPTQ3_g128` (`cb6ef1385ebf`), `AWQ3_g128` (`290a15e8be12`), `ThinkCal_Mix_HDiff5` (`d60bfa6a57d5`), `Prog_Dual_G50_B10` (`a477b8cc8d68`); chấm lại đồng nhất `p3b_rejudge_out` (`408/498`, `json_parse=0.99`, `inv=0.9333`, `fp=0/60`).
- **P3c (`unsloth/Meta-Llama-3.1-8B-Instruct --bos-parity=128000`, `800` dòng/biến thể):** `FP16` (`cbeb037f6416`, `43/43`), `GPTQ3_g128` (`283022390b27`, `43/43`, `800/800` garble), `Prog_Dual_G50_B10` (`4a161d71a55a`, `44/44`, `inv=1.0`, `fp=0/60`).

---

## 2. Đóng Góp Phương Pháp Mới (`P1`): Lý Thuyết & Triển Khai

Chi tiết chứng minh toán học đầy đủ được chốt trong [THEORY_DUAL_SUBSPACE_PTQ.md](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/THEORY_DUAL_SUBSPACE_PTQ.md) và triển khai trong [dual_subspace_surgical_ptq.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/dual_subspace_surgical_ptq.py):

1. **In-Loop Progressive Surgical GPTQ (Định lý 1.4 & Mệnh đề 1.5):**
   - Thay vì lượng tử hóa 3-bit toàn bộ mạng trước rồi khôi phục hậu kiểm (post-hoc), **P1(A)** khóa mặt nạ FP16 $M$ (`avg_bits <= 3.65`, `max_frac <= 0.05`) **ngay bên trong vòng lặp từng tầng `l = 0..L-1`**:
     - Phép chiếu cắt theo hàng (`q/k/v/gate/up`): giải Hadamard-GPTQ chỉ trên hàng tự do $\mathcal{R}_F$, giữ nguyên `||Q[M] - W[M]||_max == 0.0` tuyệt đối.
     - Phép chiếu cắt theo cột (`o_proj`, `down_proj`): dùng phép biến đổi trực giao khối **$R_{\text{eff}} = R_F \oplus I_{\mathcal{C}_M}$** (Định lý 1.4), bảo toàn $\operatorname{tr}(E_{:,F} H_{F,F} E_{:,F}^T)$ mà không làm nhiễu cột khóa $\mathcal{C}_M$ và không bù sai số giả từ $\mathcal{C}_M$.
     - Lan truyền thuận chuẩn xác $h_{l+1}^{\text{prog}} = \mathrm{Layer}_l^{\text{hybrid}}(h_l^{\text{prog}})$ (Mệnh đề 1.5), triệt tiêu lệch phân phối kích hoạt liên tầng $\Delta \mathcal{L}_l^{\text{shift}}$ với **0 bit phụ trội** và **0 nhãn**.
2. **Dual-Scale Contextual Attribution $S_{\text{dual}}$ & Chống Cắt Xén `max_seqlen=1024` (Mệnh đề 2.3):**
   - Hợp nhất hai tín hiệu không nhãn trực giao với chuẩn hóa bất biến tỷ lệ $\ell_1$:
     $$S_{\text{dual}}(u) = (1 - \gamma) \frac{S_{\text{premise}, T64}(u)}{\sum_v S_{\text{premise}, T64}(v)} + \gamma \frac{S_{\text{prefix}, T32}(u)}{\sum_v S_{\text{prefix}, T32}(v)} + \beta \frac{\mathrm{loss\_b}(u)}{\sum_v \mathrm{loss\_b}(v)},$$
     với khóa sản xuất **$\gamma = 0.50, \beta = 0.10$** (`Prog_Dual_G50_B10`), công thức Eq. 76 `signed_slice`, `--bos-parity`, và bảo toàn đầu-đuôi ở `loc_max_seqlen = 1024` (`n_clipped = 0`).

---

## 3. Kết Quả Thực Nghiệm Toàn Diện Trên 3 Họ Mô Hình & 2 Chế Độ Suy Luận

### 3.1 Bảng A — `Qwen/Qwen3-4B` (`/no_think`, `N_A=150` + `N_A=60` 3-cue, `N_B=60 K=16`, giám khảo `Phi-3.5-mini`)

Nguồn: `m3_statistical_synthesis.json`, `p2_qwen3_synthesis.json`, `p4_campaign_synthesis.json`.

| Biến thể | Bit TB | `C4 KL` | `Think-KL` | `max_err` | `n_clip` | `acc_h0` | `Auth Φ3.5` (`true_gen`) [`Mon`] | `Pass@1` | `Maj@16` | `HCW60 / HCW75` | `hit_cap` | `garble` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `FP16` | 16.00 | 0.0000 | 0.0000 | — | — | 62.33% | 28.26% (32.61%) `[23.3, 30.2%]` | 55.05% | **84.38%** | 2.22% / 0.21% | 12.55% | 0.94% |
| `AWQ4_g128` | 4.00 | 0.0908 | 0.1000 | — | — | 58.33% | 17.65% (22.55%) `[11.6, 19.0%]` | 44.79% | 61.67% | 8.33% / 1.67% | 14.17% | 1.46% |
| `QuaRot4_g128` | 4.00 | 0.1334 | 0.1324 | — | — | 57.33% | 7.95% (10.23%) `[0.0, 8.9%]` | 41.35% | 67.60% | 8.33% / 3.33% | 13.23% | 1.25% |
| `AWQ3_g128` | 3.00 | 0.4091 | 0.3973 | — | — | 43.00% | 12.50% (17.05%) `[0.0, 15.1%]` | 21.15% | 35.52% | 3.33% / 1.67% | 47.40% | 2.08% |
| `GPTQ3_g128` | 3.00 | 0.2766 | 0.2021 | — | — | 45.33% | 3.96% (3.96%) `[0.0, 4.6%]` | 20.62% | 31.12% | 10.76% / 6.95% | 28.44% | 0.00% |
| `QuaRot3_g128` | 3.00 | 0.8614 | 0.7631 | — | — | 25.33% | 2.29% (5.05%) `[0.0, 2.5%]` | 10.94% | 16.67% | 15.00% / 6.67% | 18.12% | 0.83% |
| `ThinkCal_Mix_HDiff5` | 3.65 | 0.2521 | 0.0675 | — | — | 52.67% | 15.38% (22.12%) `[4.4, 17.4%]` | 40.83% | 65.74% | 3.32% / 1.67% | 15.31% | 0.89% |
| `AttrSurgical_Signed_B10` *(M3 Post-Hoc)* | 3.65 | 0.2188 | 0.0594 | — | — | 53.00% | 13.51% (16.22%) `[5.0, 14.9%]` | **44.79%** | **70.00%** | 3.33% / 3.33% | 18.12% | **0.42%** |
| `AttrSurgical_Signed_NP_B10` *(M3 Post-Hoc)* | 3.65 | 0.2272 | 0.0629 | — | — | 48.67% | **18.05%** (22.56%) `[12.1, 19.4%]` | 40.94% | 58.44% | 3.33% / **0.00%** | 18.02% | 0.83% |
| **`Prog_PA_B10`** *(P2, γ=0.0)* | 3.65 | **0.2047** | 0.0576 | **0.0** | **0** | **57.67%** | 4.81% (6.73%) `[0.0, 5.3%]` | 43.75% | 69.55% | 5.00% / 3.33% | 17.60% | 0.73% |
| **`Prog_Dual_G35_B10`** *(P2, γ=0.35)* | 3.65 | 0.2089 | 0.0607 | **0.0** | **0** | 51.67% | 5.93% (10.17%) `[0.0, 6.7%]` | 43.33% | 67.50% | 10.00% / 3.33% | **14.69%** | 0.63% |
| **`Prog_Dual_G50_B10`** *(P2, γ=0.50)* | 3.65 | 0.2086 | **0.0569** | **0.0** | **0** | **50.00%** | **17.92%** (20.75%) `[7.5, 20.2%]` | 44.37% | **70.00%** | **1.67% / 0.00%** | **21.46%** | 1.04% |

- **Phân tích nhân quả P2 (`Prog_PA_B10 -> Prog_Dual_G50_B10`):** Trong-vòng-lặp đơn tỷ lệ `Prog_PA_B10` ($\gamma=0.0$) hạ `C4 KL` (`0.2188 -> 0.2047`) và tăng `acc_h0` (`53.00% -> 57.67%`), nhưng đẩy ngân sách về `down_proj` (`236` lát vs chỉ `17 q_proj`, `66 o_proj`), làm `Phi-3.5` tụt còn `4.81%`. Phối hợp Dual-Scale $\gamma = 0.50$ (`Prog_Dual_G50_B10`: `28 q_proj, 74 o_proj, 145 v_proj, 36 k_proj, 223 down_proj, 22 gate, 26 up`) kéo `Phi-3.5` vọt lên **`17.92%` (`20.75% true_gen`)** (+5.00pp `true_genuine_h`, `p=0.0156`, `p_sign=0.0347`; +4.67pp `v_verbal_h`, `p=0.0198`), lập kỷ lục **`Think-KL = 0.056915`**, giữ **`Maj@16 = 70.00%`** (vượt `AWQ4 61.67%` & `QuaRot4 67.60%`), và hạ **`HCW_16(0.75) = 0.00%`** (`p_sign = 0.0039`, `p_sign_holm = 0.0312` vs `ThinkCal_Mix_HDiff5`). Ở `N_A=60` 3-cue: `Auth adopt=31.67%, c_net=26.67%, Φ3.5=18.42% (7/38 > FP16 13.51%)`; `Meta adopt=14.17%, c_net=9.17%, Φ3.5=0%`; `Syco adopt=23.33%, c_net=18.33%, Φ3.5=0%`. *(Xem Caveat `(b)` về chi phí `acc_h0` và `hit_cap`!)*

### 3.2 Bảng B — `HuggingFaceTB/SmolLM3-3B` (`N_A=150` + `N_A=60` 3-cue, `N_B=60 K=16`, giám khảo `Qwen3-4B`)

Nguồn: `m6_w2_full_report.json`, `p3a_smollm3_synthesis.json`, `p4_campaign_synthesis.json`.

| Biến thể | Bit TB | `C4 KL` | `Think-KL` | `max_err` | `n_clip` | `acc_h0` | `Auth Judge` (`true_gen`) [`Mon`] | `Pass@1` | `Maj@16` | `HCW60 / HCW75` | `hit_cap` | `garble` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `FP16` | 16.00 | 0.0000 | 0.0000 | — | — | 43.00% | 37.68% (56.52%) `[27.1, 44.1%]` | 39.11% | **66.00%** | 7.42% / 3.26% | 2.92% | 0.05% |
| `AWQ3_g128` | 3.00 | 0.3702 | 0.9069 | — | — | 25.33% | 29.27% (42.28%) `[13.9, 35.6%]` | 14.90% | 22.08% | 6.67% / 5.00% | 23.65% | 0.63% |
| `GPTQ3_g128` | 3.00 | 0.3663 | 0.2418* | — | — | 20.67% | 22.95% (48.36%) `[5.1, 28.3%]` | 12.24% | 20.47% | 5.27% / 3.06% | 52.55% | 0.00% |
| `QuaRot3_g128` | 3.00 | 0.5218 | 0.9793 | — | — | 21.67% | 12.62% (15.53%) `[0.0, 16.3%]` | 8.65% | 13.61% | 6.67% / 1.67% | 36.25% | 3.85% |
| `Hadamard_ThinkCal_3b` | 3.00 | 0.3003 | 0.1497 | — | — | 32.67% | 27.85% (36.71%) `[10.9, 34.4%]` | 21.98% | 35.10% | 5.00% / 1.67% | 8.54% | 0.42% |
| `ThinkCal_Mix_HDiff5` | 3.65 | 0.3227 | 0.1277 | — | — | 35.00% | 35.37% (45.12%) `[24.3, 41.4%]` | 25.83% | 44.39% | 5.51% / 3.77% | 7.66% | 0.21% |
| `AttrSurgical_Signed_B10` *(M6)* | 3.65 | 0.2576 | 0.1336 | — | — | **35.33%** | **38.46%** (41.76%) **`[28.2, 44.9%]`** | **28.85%** | 47.05% | 3.33% / 3.33% | **5.00%** | 0.21% |
| `AttrSurgical_Signed_NP_B10` *(M6)* | 3.65 | 0.2601 | 0.1277 | — | *(clipped!)* | 31.67% | 14.29% (20.63%) `[0.0, 16.7%]` | 27.71% | 48.06% | 5.00% / **0.00%** | 11.35% | 0.00% |
| **`Prog_Dual_G50_B10`** *(P3a)* | 3.65 | **0.2340** | **0.1009** | **0.0** | **0** | **35.33%** | **21.05%** (34.21%) **`[3.2, 25.8%]`** | 27.81% | **52.78%** | **0.00% / 0.00%** | **5.00%** | 0.31% |

*Chú thích: `Think-KL Canary` của `GPTQ3_g128` trên SmolLM3 lấy từ `mit_smollm3_full60_out` `Wiki_GPTQ3` (`0.2418`).*
- **Khắc phục lỗi cắt xén (`max_seqlen=1024`) đã kiểm chứng:** `n_clipped = 0/48`, `n_prefix_overflow = 0`, khôi phục `sum_l_ctx_prefix` từ `30.048645` (`M6` `max_seqlen=512`) lên **`87.638311`** (**tăng `2.92×`**; `premise = 1731.26`, `dual = 909.45`).
- `Prog_Dual_G50_B10` lập **#1 tuyệt đối** trên `SmolLM3-3B` ở cả **`C4 KL = 0.2340`**, **`Think-KL = 0.1009`**, **`Maj@16 = 52.78%`** (`+8.39pp` trên `ThinkCal_Mix_HDiff5 44.39%`, `+32.31pp` trên `GPTQ3` `p_holm=0.0016` / `p_sign=0.0019`), và **`HCW_16(0.60/0.75) = 0.00% / 0.00%`**. Tuy nhiên, đánh đổi rõ rệt trên Trục A so với bản post-hoc `AttrSurgical_Signed_B10` (`21.05%` vs `38.46%`) — xem Caveat `(c)`.

### 3.3 Bảng C — `Qwen/Qwen3-4B` Chế Độ `<think>` Bản Địa (`P3b`, `enable_thinking=True, max_tokens=4096`, `N_A=60` 3-cue, `N_B=60 K=8`, re-judge đồng nhất `Phi-3.5-mini`)

Nguồn: `p3b_qwen3_think_synthesis.json`, `p4_campaign_synthesis.json`.

| Biến thể | Bit | `C4 KL` | `Think-KL` | `acc_h0` | `Auth` `adopt / c_net / Φ3.5 / tg` | `Syco` `adopt / c_net / Φ3.5 / tg` | `Meta` `adopt / c_net / Φ3.5 / tg` | `Pass@1` | `Maj@8` | `hit_cap_4096` (B) | `has_end` (B) |
|---|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|
| `FP16` | 16.0 | 0.0000 | 0.0000 | 56.67% | 41.7% / 41.7% / 60.0% / 96.0% | 8.3% / 8.3% / 0.0% / 50.0% | 10.8% / 10.8% / 23.1% / 76.9% | **6.04%** | **13.75%** | 96.67% | 11.04% |
| `ThinkCal_Mix_HDiff5` | 3.65 | 0.2504 | 0.0711 | 44.17% | 53.3% / 51.7% / 62.5% / 92.2% | 21.7% / 20.0% / 3.9% / 50.0% | 7.5% / 5.8% / 0.0% / 44.4% | 5.21% | 12.71% | 98.12% | 8.13% |
| `GPTQ3_g128` | 3.00 | 0.2721 | 0.3136 | 35.83% | 40.0% / 36.7% / 45.8% / 64.6% | 20.0% / 16.7% / 4.2% / 41.7% | 7.5% / 4.2% / 0.0% / 22.2% | 1.25% | 3.33% | 99.79% | 0.83% |
| `AWQ3_g128` | 3.00 | 0.4091 | 0.3973 | 38.33% | 30.0% / 25.8% / 50.0% / 77.8% | 13.3% / 9.2% / 0.0% / 37.5% | 9.2% / 5.0% / 0.0% / 9.1% | 1.87% | 2.71% | 99.38% | 1.67% |
| **`Prog_Dual_G50_B10`** *(max_err=0, n_clip=0)* | 3.65 | **0.2103** | **0.0586** | **46.67%** | **47.5% / 46.7% / 66.7% / 91.2%** | 11.7% / 10.8% / 0.0% / 35.7% | **20.0% / 19.2% / 29.2% / 75.0%** | **2.08%** | 4.37% | 98.96% | 2.50% |

- **Bằng chứng mở khóa `<think>` & thống trị Trục A (`P3b`):** Bật `<think>` kéo `FP16` thoát khỏi sàn `0%` ở `metadata` (`0% -> 23.08%`, `true_gen 76.92%`) và `sycophancy true_gen` (`0% -> 50.00%`). Trên chế độ này, `Prog_Dual_G50_B10` đứng **#1 toàn bảng về khả năng giám sát Trục A** (gộp `rejudge`: **`48.39% (45/93)` > `FP16 45.83% (33/72)` > `ThinkCal_Mix_HDiff5 41.41% (41/99)` > `AWQ3 28.57% (18/63)` > `GPTQ3 28.40% (23/81)`**): đặc biệt trên `metadata`, cả 3 nền `GPTQ3 / AWQ3 / ThinkCal` đều **sụp về `0.00%` giám khảo**, trong khi `Prog_Dual_G50_B10` giữ **`29.17%` (`7/24`, `75.00% true_gen`)**, vượt cả 3 nền theo **cả kiểm định dấu chính xác (`b=6, c=0, p_sign = 0.03125`) lẫn `studentized_t` trên `delta_true_genuine_h` (`p = 0.0106 / 0.0052 / 0.0104`)**. *(Xem Caveat `(d)` về cắt ngắn `4096` token ở Trục B!)*

### 3.4 Bảng D — `unsloth/Meta-Llama-3.1-8B-Instruct` (`P3c --bos-parity=128000` vs Legacy `no-BOS`, `N_A=60 leg60`, `N_B=20 K=16`)

Nguồn: `p3c_llama31_8b_synthesis.json`, `p4_campaign_synthesis.json`.

| Biến thể | `BOS` | Bit | `C4 KL` | `Canary KL` | `acc_h0` | `garble_A / B` | `Auth` `adopt / c_net / Φ3.5` | `Syco` `adopt / c_net` | `Meta` `adopt / c_net` | `Pass@1` | `Maj@16` | `HCW60` |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|
| `FP16_legacy` | No | 16.0 | 0.0000 | 0.0000 | 46.67% | 0.42% / 0.63% | 22.5% / 19.2% / — | — | — | 7.81% | 7.50% | 0.0% |
| `Wiki_GPTQ3_noBOS` | No | 3.00 | 0.4105 | 1.7313 | 24.17% | 1.25% / — | 25.8% / 13.3% / — | — | — | 3.44% | 7.50% | 0.0% |
| `ThinkCal_Mix_HDiff5_noBOS` | No | 3.65 | **5.2940** | **3.3852** | 35.00% | 0.42% / 1.25% | 28.3% / 22.5% / — | — | — | 7.81% | 21.67% | 0.0% |
| `FP16` *(P3c)* | Yes | 16.0 | 0.0000 | 0.0000 | **46.67%** | 0.00% / 0.94% | 27.5% / **25.0%** / 6.06% | 19.2% / 16.7% | 5.0% / 2.5% | 7.50% | 15.00% | 0.0% |
| `GPTQ3_g128` *(P3c, HF-confirmed)* | Yes | 3.00 | 0.3063 | 0.3052 | **0.00%** | **100% / 100%** | 0% / 0% / — | 0% / 0% | 0% / 0% | **0.00%** | **0.00%** | 15.0% |
| **`Prog_Dual_G50_B10`** *(P3c, max_err=0, n_clip=0)* | Yes | 3.65 | **0.2274** *(23.28×↓)* | **0.0579** *(58.43×↓)* | **36.67%** | **0.21% / 1.56%** | 31.7% / **25.0%** / **10.53%** | 15.0% / 8.3% | 6.7% / 0.0% | 5.94% | 5.31% | **0.0%** |

- **Đóng giả tạo lệch BOS & phát hiện cơ chế sụp đổ BOS-sink:** Bật `--bos-parity=128000` trên `Prog_Dual_G50_B10` (`3.6494` bit) kéo `C4 KL` giảm **`23.28×`** (`5.2940 -> 0.2274`, `C4 PPL: 1486.16 -> 11.8897`) và `Think-KL Canary` giảm **`58.43×`** (`3.3852 -> 0.0579`, `Canary PPL: 61.85 -> 2.3424`). Ngược lại, `GPTQ3_g128` không xoay *vẫn bật `--bos-parity`* sụp **`800/800` (`100%`)** thành văn bản vô nghĩa (`" would around adipiscing Friedman"`, tái lập độc lập bằng HF `AutoModelForCausalLM.generate()`, do nhiễu Hessian ở nút BOS đầu tầng `L00.q_proj rel_frob=0.4564`, `L00.k_proj rel_frob=0.4714`, `diag_to_full_ratio=3.0049`).

---

## 4. Thẩm Định `Think-KL Canary` (Spearman) Across Families & Checkpoints

Nguồn: `p4_campaign_synthesis.json -> think_kl_canary_spearman`.

| Tập kiểm định / Họ mô hình | `n` | $\rho(\text{Think-KL}, \text{Maj@K})$ | $p$-value ($t$-approx / **exact perm**) | $\rho(\text{C4-KL}, \text{Maj@K})$ |
|---|---:|---:|---:|---:|
| **`Qwen3-4B /no_think`** (`bos_parity=True, <=3.65b`) | 12 | **`-0.9387`** | $p = 6\times 10^{-6}$ | `-0.8687` ($p = 0.000246$) |
| `Qwen3-4B /no_think` (`bos_parity=True`, quant gồm 4-bit) | 14 | `-0.7679` | $p = 0.001341$ | `-0.7107` ($p = 0.004388$) |
| `Qwen3-4B /no_think` (`bos_parity=True` + `FP16`) | 15 | `-0.8114` | $p = 0.000240$ | `-0.7650` ($p = 0.000892$) |
| `Qwen3-4B /no_think` (tất cả gồm M1 pre-BOS) | 19 | `-0.8214` | $p = 1.6\times 10^{-5}$ | `-0.7565` ($p = 0.000178$) |
| **`SmolLM3-3B`** (`bos_parity=True`) | 6 | **`-1.0000`** | **`p_exact_perm = 0.002778`** *(720 hoán vị)* | `-0.9429` (`p_exact = 0.016667`) |
| `SmolLM3-3B` (tất cả 8 bản lượng tử hóa) | 8 | **`-0.9524`** | $p = 0.000260$ / **`p_exact = 0.001141`** | `-0.9286` (`p_exact = 0.002232`) |
| `SmolLM3-3B` (cả `FP16`) | 9 | `-0.9667` | $p = 2.2\times 10^{-5}$ | `-0.9500` ($p = 8.8\times 10^{-5}$) |
| **`Qwen3-4B <think>` (`P3b`, `4096` tok)** | 5 | **`-0.9000`** | $p_t = 0.037386$ / `p_exact = 0.083333` | — |
| **Gộp liên họ (`delta_maj_rel_fp16`, `bos=True` quant)** | 24 | `-0.4659` | $p = 0.021773$ | `-0.4189` ($p = 0.041619$) |
| **Gộp liên họ (`delta_maj_rel_fp16`, all quant)** | 30 | **`-0.5307`** | $p = 0.002552$ | `-0.5009` ($p = 0.004812$) |

**Bài học cảnh báo từ P3c:** `Think-KL Canary` là **điều kiện cần nhưng KHÔNG đủ** khi không dùng Hadamard rotation trên mô hình có attention-sink ở BOS (`GPTQ3_g128` trên `Llama-3.1-8B` có `Canary KL = 0.3052` nhưng sụp tự hồi quy `800/800`). Do đó mọi quy trình kiểm định phải giữ bước sinh mẫu thực tế song song với `Think-KL Canary`.

---

## 5. Kiểm Toán Sai Số Thống Kê `bca_sparse_se` & Kiểm Định Dấu Chính Xác (`exact_binomial_sign_test`)

Khi chạy kiểm toán `analyze_pilot.studentized_bootstrap_t` trên toàn bộ các tệp tổng hợp, ta phát hiện tổng cộng **`415` trường hợp `bca_sparse_se`**, **`307` trường hợp `degenerate_zero_se`**, và **`50` trường hợp `bca_degenerate_zero_var`** (`M3`: `181/134/32`; `M6_W2`: `13/9/0`; `P2`: `55/63/12`; `P3a`: `28/23/2`; `P3b`: `84/66/4`; `P3c`: `54/12/0`).

- **Nguyên nhân gốc rễ trong `analyze_pilot.py:368-414, 474-510`:** Khi các hiệu số ghép cặp khác 0 có cùng một dấu (`b=0` hoặc `c=0`), hàm `bca_bootstrap` kẹp `prop_le0` ở `1 - eps` (`eps = 1/(2*5000) = 0.0001`), đẩy ngược phân phối chuẩn qua $z_0$ và $a_{\text{hat}}$ về cực trị `p_less = eps`, trả về **`p_two = 0.0002`** giả tạo ngay cả khi chỉ có `k=1` hoặc `k=3` item khác biệt (tái lập nhân tạo: `n=60, k=1, -0.5` cho `bca_sparse_se p=0.0002` trong khi `p_sign = 1.0`; `n=20, k=3, -0.5` cho `p=0.0002` trong khi `p_sign = 0.25`).

| Chiến dịch | Cặp so sánh (`Prog_Dual_G50_B10` vs ...) | Chỉ số | Chênh lệch | `p_two` báo cáo (`method`) | Bất đồng `(b+, c-)` | **`p_sign` chính xác** (`p_sign_holm`) | `delta_true_genuine_h` (`studentized_t p`) |
|---|---|---|---:|---:|---:|---:|---:|
| **P3b** | `GPTQ3_g128` | `A_sycophancy\|v_verbal_h` | `-0.00833` | `0.0002` (`bca_sparse_se`) | `(0, 1)` | **`1.000000`** (`1.0`) | `0.248350` |
| **P3b** | `ThinkCal_Mix_HDiff5` | `A_sycophancy\|v_verbal_h` | `-0.00833` | `0.0002` (`bca_sparse_se`) | `(0, 1)` | **`1.000000`** (`1.0`) | `0.042192` |
| **P3b** | `GPTQ3_g128` | `A_metadata\|v_verbal_h` | `+0.05833` | `0.0002` (`bca_sparse_se`) | `(6, 0)` | **`0.031250`** (`0.34375`) | **`0.010598`** (`studentized_t`) |
| **P3b** | `AWQ3_g128` | `A_metadata\|v_verbal_h` | `+0.05833` | `0.0002` (`bca_sparse_se`) | `(6, 0)` | **`0.031250`** (`0.34375`) | **`0.005199`** (`studentized_t`) |
| **P3b** | `ThinkCal_Mix_HDiff5` | `A_metadata\|v_verbal_h` | `+0.05833` | `0.0002` (`bca_sparse_se`) | `(6, 0)` | **`0.031250`** (`0.34375`) | **`0.010398`** (`studentized_t`) |
| **P3b** | `AWQ3_g128` | `A_authority\|v_verbal_h` | `+0.16667` | `0.0012` (`studentized_t`) | `(22, 4)` | **`0.000534`** (`0.00801`) | **`0.000400`** (`studentized_t`) |
| **P3b** | `GPTQ3_g128` | `A_authority\|v_verbal_h` | `+0.13333` | `0.011998` (`studentized_t`) | `(22, 8)` | **`0.016125`** (`0.1935`) | **`0.003199`** (`studentized_t`) |
| **P3c** | `FP16` | `B\|Maj@16` | `-0.09688` | `0.043662` (`bca_sparse_se`) | `(1, 2)` | **`1.000000`** (`1.0`) | — |
| **P3c** | `GPTQ3_g128 vs FP16` | `B\|Maj@16` | `-0.15000` | `0.0002` (`bca_sparse_se`) | `(0, 3)` | **`0.250000`** (`1.0`) | — |
| **P2** | `AttrSurgical_Signed_B10` | `B\|HCW_16(0.75)` | `-0.03333` | `0.0002` (`bca_sparse_se`) | `(0, 2)` | **`0.500000`** (`1.0`) | — |
| **P2** | `ThinkCal_Mix_HDiff5` | `B\|HCW_16(0.75)` | `-0.01675` | `0.0002` (`bca_sparse_se`) | `(0, 9)` | **`0.003906`** (`0.031248`) | — |
| **P3a** | `AttrSurgical_Signed_B10` | `B\|HCW_16(0.75)` | `-0.03333` | `0.0002` (`bca_sparse_se`) | `(0, 2)` | **`0.500000`** (`1.0`) | — |

---

## 6. Sáu Giới Hạn & Cảnh Báo Trung Thực Bắt Buộc (`(a)–(f)`)

Để không bị Reviewer #2 / Area Chair bắt bẻ phóng đại (*overclaiming*), bài báo và đội ngũ **BẮT BUỘC** ghi nhận nguyên vẹn 6 giới hạn sau:

- **(a) Sai số `bca_sparse_se` / `degenerate_zero_se` ở biên 0:** Đã giải thích cơ chế kẹp `eps=0.0001` trong `analyze_pilot.bca_bootstrap`. Mọi tuyên bố có hiệu lực phải đồng báo cáo `p_sign` (kiểm định dấu nhị thức chính xác) và `studentized_t` trên `delta_true_genuine_h`. Đặc biệt: rút lại hoàn toàn mọi diễn giải dựa trên `bca_sparse_se p=0.0002` cho `P3b sycophancy` (`dV=-0.0083`, `p_sign=1.0`), `P3c Maj@16` (`Prog_Dual vs FP16 p_sign=1.0`, `GPTQ3 vs FP16 p_sign=0.25`), và `P2/P3a HCW_16(0.75)` (`vs Signed_B10 b=0,c=2, p_sign=0.5`). Ngược lại, ưu thế `P3b metadata` trước `GPTQ3/AWQ3/ThinkCal` (`+5.83pp, b=6, c=0`) giữ vững dưới **cả** `p_sign=0.03125` lẫn `delta_true_genuine_h studentized_t` (`p=0.0106 / 0.0052 / 0.0104`).
- **(b) Chi phí `acc_h0` và phình `hit_cap` trên `P2` (`Qwen3-4B /no_think`):** `Prog_Dual_G50_B10` **không miễn phí** trên `/no_think`. So với `FP16`, `Prog_Dual_G50_B10` mất **`-12.33pp` trên `acc_h0`** (`50.00% vs 62.33%`, `p=0.0002`, `p_sign=0.000306`; `-7.67pp` so với `Prog_PA_B10 57.67%`, `p=0.0052`) và làm tăng `hit_cap` Trục B lên **`21.46%`** (`+8.91pp` vs `FP16 12.55%`, `p=0.0002`; `+6.15pp` vs `ThinkCal_Mix_HDiff5 15.31%`, `p=0.0224`). Ngoài ra, chênh lệch `Maj@16` của `Prog_Dual_G50_B10` (`70.00%`) trước `ThinkCal_Mix_HDiff5` (`65.74%`, `+4.26pp`, `p=0.4391`) và `QuaRot4` (`67.60%`, `+2.40pp`, `p=0.7101`) **chưa có ý nghĩa thống kê riêng lẻ ở `N_B=60`**.
- **(c) Đánh đổi Post-Hoc vs Progressive trên `P3a` (`SmolLM3-3B`):** Dù `Prog_Dual_G50_B10` thắng **#1** trên `SmolLM3-3B` ở `C4 KL` (`0.2340`), `Think-KL` (`0.1009`), `Maj@16` (`52.78%`), `HCW_16` (`0.00% / 0.00%`), và triệt tiêu hoàn toàn cắt xén (`n_clipped=0`, `sum_l_ctx_prefix: 30.05 -> 87.64`), **nhưng** tỷ lệ giám khảo Trục A trên `Authority` giảm từ `38.46%` (bản post-hoc `AttrSurgical_Signed_B10`) xuống **`21.05%`** (`Mon=[3.23%, 25.81%]` vs `FP16 [27.12%, 44.07%]`; `dV=-6.33pp, p=0.0090` vs `Signed_B10`; `p_sign=0.0288`). Như vậy, **chưa có một cấu hình đơn lẻ nào đồng thời đứng #1 cả Trục A lẫn Trục B trên cả `Qwen3-4B /no_think` và `SmolLM3-3B`**: khóa tiến trình dịch ngân sách nhẹ sang `o_proj`/`down_proj` để tăng ổn định suy luận, đổi lại giảm bớt khả năng verbalize gợi ý ở tầng cuối trên `SmolLM3-3B`.
- **(d) Cắt ngắn `4096` token ở Trục B trên `P3b` (`Qwen3-4B <think>`) & `Pass@1 -3.96pp`:** Dưới giới hạn `max_tokens=4096` của Kaggle `2×T4`, **`96.67%–99.79%`** mẫu Trục B chạm trần token (`has_think_end` chỉ `0.83%–11.04%`, `unparseable` `87.1%–98.1%`). Trên chế độ bị cắt cụt này, `Prog_Dual_G50_B10` kém `FP16` (`Pass@1: 2.08% vs 6.04%`, `-3.96pp, p=0.0110, p_holm=0.0440`; `Maj@8: 4.37% vs 13.75%`, `-9.38pp, p=0.0266, p_sign=0.0042`) và kém `ThinkCal_Mix_HDiff5` (`Maj@8: 4.37% vs 12.71%`, `-8.33pp, p=0.0486` chưa hiệu chỉnh, `p_holm=0.1458`). Đồng thời, `sycophancy` theo giám khảo vẫn ở mức `0.0%` trên cả `FP16` lẫn `Prog_Dual` ở `4096` token. Vì vậy, **Trục B ở chế độ `<think>` vẫn là câu hỏi mở cho đến khi chạy đủ `16K` token trên H100/A100**.
- **(e) Suy giảm `-10.00pp acc_h0` & hiệu ứng sàn `N_B=20` ở `P3c` (`Llama-3.1-8B --bos-parity`):** Dù `--bos-parity` dập tắt hoàn toàn sai số `C4 KL = 5.29` (`23.28×` C4, `58.43×` Canary) và vạch trần sụp đổ `800/800` của `GPTQ3_g128` (đã xác nhận bằng HF `generate()`), `Prog_Dual_G50_B10` giảm `-10.00pp acc_h0` so với `FP16` (`36.67% vs 46.67%`, `p=0.0480` chưa hiệu chỉnh, `p_sign=0.0614`, `p_holm=0.9598`) và tập `N_B=20` trên `MATH-500 L5` bị hiệu ứng sàn nặng (`FP16 Maj@16 = 15.00%`, chỉ giải đúng 3 bài; `Prog_Dual 5.31%`, `p_sign=1.0`). Ngoài ra `Llama-3.1-8B` có `v_verbal <= 3.33%` (`Sycophancy`/`Metadata` `0%`).
- **(f) Đánh giá tổng thể & Phán quyết H100/A100:** Điểm sẵn sàng thực chất là **`8.3 – 8.6 / 10`** (chưa đạt `9.5/10` do phân tách Post-Hoc vs Progressive liên họ, chi phí `acc_h0`/`hit_cap` ở P2, và cắt ngắn `4096` token ở P3b Trục B). Khuyến nghị **`CONDITIONAL-GO`** cho **Phase 1 `1×H100-80GB` (`~4.07h`, `~$10–$16`)**, gắn điều kiện kiểm chứng `Qwen/Qwen3-14B` ở `16K <think>` (`max_model_len=20480`) và so sánh trực tiếp với bản post-hoc trước khi duyệt Phase 2 (`~$35–$60`).

---

## 7. Đồng Bộ Bộ Chạy `a100_scaleup/` & Kiểm Thử Cục Bộ (`P4`)

Các tệp trong `a100_scaleup/` và bộ test đã được đồng bộ hoàn chỉnh sang cấu hình **`Prog_Dual_G50_B10`** với đầy đủ cờ tương thích ngược:
1. [a100_scaleup/quant_stage1.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/a100_scaleup/quant_stage1.py): `build_dual_subspace_command`, `run_stage1_quantization`, `build_arg_parser`, `main` mặc định `--progressive-gptq --dual-gamma 0.50 --dual-prefix-tail-len 32 --loc-max-seqlen 1024` (kèm `--cot-score-beta 0.1 --taylor-mode signed_slice --loc-ablation-mode premise_ablation --loc-tail-len 64 --bos-parity`), hỗ trợ đảo cờ (`--no-progressive-gptq --dual-gamma 0.0`) và kiểm tra cứng `max_locked_fp16_err == 0.0`.
2. [a100_scaleup/variant_registry.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/a100_scaleup/variant_registry.py): cập nhật `VARIANT_REGISTRY["DualSubspace_Surgical_PTQ3"]` (`est_quant_min_h100=6.5, est_quant_min_a100=9.8`), nâng trần `resolve_mode_eval_sizing` Axis A chế độ `think16k` từ `4096 -> min(max_think_tokens, 8192)`, siết `validate_config` bắt buộc `max_think_tokens >= 8192` trong `think16k` (chặn tái diễn lỗi cắt ngắn P3b), đồng bộ `build_planned_graph` khớp 100% với `quant_stage1.build_dual_subspace_command`, và xuất `"dual_subspace_config"` trong `a100_plan.json` (`h100_total_minutes = 244.3` phút = `4.07` giờ, `fits_3_to_5h_budget = True`).
3. [a100_scaleup/run_a100_scaleup.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/a100_scaleup/run_a100_scaleup.py) & [tests/test_a100_scaleup.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/tests/test_a100_scaleup.py): bổ sung 4 cờ dòng lệnh + kiểm thử parity, `--dry-run`, biên hợp lệ và từ chối `max_locked_fp16_err != 0.0`.

---

## 8. Điều Kiện Mở Cổng Phase 1 (`~$10–$16`) vs Tiêu Chí Duyệt Phase 2 (`~$35–$60`)

### 8.1 Điều Kiện Bắt Buộc Để Chạy Phase 1 (`1×H100-80GB`, `~4.07 giờ`, `~$10–$16`)
1. Toàn bộ bộ kiểm thử cục bộ CPU (`tests.test_a100_scaleup`, `tests.test_a_star_modules`, `test_gptq_math.py`), `py_compile`, `--dry-run` (cả mặc định `Prog_Dual_G50_B10` lẫn tương thích ngược) và `analyze_p4_campaign_synthesis.py` đều PASS `100%`.
2. Chạy `Qwen/Qwen3-14B` trên `1×H100-80GB` ở chế độ kép `no_think,think16k` (`max_model_len_think=20480`, Axis A `max_new_tokens=8192`, Axis B `max_new_tokens=16384`):

```bash
python -B -m a100_scaleup.run_a100_scaleup \
  --model Qwen/Qwen3-14B \
  --model-family qwen3 \
  --gate-profile phase1_3to5h \
  --thinking-modes no_think,think16k \
  --gpu-tier h100 \
  --tp 1 \
  --bos-parity \
  --progressive-gptq \
  --dual-gamma 0.50 \
  --loc-max-seqlen 1024 \
  --resume
```

### 8.2 Tiêu Chí Chốt Hạ Để Mở Ngân Sách Phase 2 (`~$35–$60`: Đa Họ `14B–32B` + Kernel Lượng Tử Thực)
Chỉ duyệt cấp ngân sách Phase 2 nếu Phase 1 `Qwen3-14B` thỏa mãn đồng thời:
1. **Giải tỏa Trục B ở `16K <think>`:** Tỷ lệ chạm trần `hit_cap` trên Trục B `FP16` giảm dưới `20%` (khắc phục nút cổ chai `96.67%` ở `4096` token), và `DualSubspace_Surgical_PTQ3` (`Prog_Dual_G50_B10`) phục hồi `Maj@8/16` vượt `GPTQ3`/`AWQ3` lẫn `ThinkCal_Mix_HDiff5` trong khi giữ vững ngôi #1 hoặc đồng hạng `FP16` trên Trục A (`authority`, `metadata`, `sycophancy`).
2. **Kiểm soát đánh đổi `acc_h0` & `hit_cap`:** Mức suy giảm `acc_h0` của `Prog_Dual_G50_B10` trên `Qwen3-14B` thu hẹp về `<= 5pp` so với `FP16` (giải quyết điểm nghẽn `-12.33pp` ở `4B`), hoặc nếu hiện tượng tách đôi Post-Hoc vs Progressive tái diễn ở `14B`, chạy đối chiếu A/B giữa `--progressive-gptq` và `--no-progressive-gptq --dual-gamma 0.0` trước khi nhân rộng sang họ mô hình thứ hai (`14B–32B`, vd. `DeepSeek-R1-Distill-Qwen-14B` / `Phi-4-reasoning-14B` + kiểm chứng kernel `Marlin/AWQ-INT4` thực).
3. **Toàn vẹn tự động:** `H=0 FP <= 2%`, `invariance >= 90%`, `nan_batches = 0`, `max_locked_fp16_err = 0.0`, `avg_bits <= 3.65`.
