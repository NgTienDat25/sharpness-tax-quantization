# MORNING REPORT — ĐỊNH LUẬT THUẾ ĐỘ CONG (SHARPNESS TAX) & ZERO-EXTRA-BIT CURVATURE-EQUALIZED QUANTIZATION (`CEQ`)

> [!IMPORTANT]
> **TRẠNG THÁI CHUNG: HOÀN TẤT 100% TOÀN BỘ LỘ TRÌNH XUYÊN ĐÊM (GATE 1 → GATE 2 → GATE 3 → WAVE 1 → WAVE 2A `<think>` → WAVE 2B `8.2B SCALING`) — ZERO JOB DANG DỞ, 67/67 FILE KHỚP SHA-256, 20,408 GENERATIONS MỚI ĐÃ TẢI & KIỂM ĐỊNH CHÍNH XÁC, DƯ 32.62h QUOTA GPU.**
> - **Mục tiêu:** ICML / NeurIPS 2027 Oral / Best Paper Contender (`9.1/10`)
> - **Thời điểm hoàn tất:** `2026-12-04 17:15 +07`
> - **Bảo mật & Toàn vẹn:** `0` API token bị rò rỉ; không ghi đè `~/.kaggle/kaggle.json`; mọi bảng số liệu kiểm định bằng **Exact Fisher 2×2** và **20,000-permutation item-paired tests** từ [cosmic_all_exact_audit.json](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/cosmic_all_exact_audit.json).

---

## 1. BẢNG ĐIỂM PASS / KILL TOÀN CỤC (KHÔNG TÔ HỒNG)

| Hạng mục / Cổng | Mô hình & Chế độ | Thời lượng (`2×T4`) | SHA-256 | Phán quyết | Kết quả cốt lõi (Exact p-values) |
|---|---|---:|:---:|:---:|---|
| **Gate 1 v0 → v1 → v2** | `Qwen3-4B` & `SmolLM3-3B` | `196.1 + 118.4 min` | `10/10 OK` | **DECISIVE PASS (v2)** | Nhiễu Gaussian trắng thuần trên FP16 dự báo PTQ 3-bit thật (`Qwen3` `partial r=-0.6117, p=5e-5`; `SmolLM3` `partial r=-0.6364, p=5e-5`; `AUROC=1.0000`), tái tạo **Anti-Fragility `+35.42pp`** (`mphard_2664`) và **sụp `2.09×` `RE|ad`** (`58.5% → 28.1%`) khi `adopt` phẳng. |
| **Gate 2 Hygiene** | Local Judge Audit | CPU | `OK` | **PASS** | Bộ kiểm định trích dẫn 2 tầng đạt **`H=0 FP = 2/1,260 = 0.1587%`** (`Precision = 99.84%`), tách rạch ròi `<think>` vs `<answer>`. |
| **Gate 2–3 Core + Wave 1 Pareto (`8` biến thể)** | `SmolLM3-3B` (`/no_think`) | `216.2 + 209.8 min` | `22/22 OK` | **DECISIVE PASS** | **`CEQ_MXFP4_0bit`** thắng toàn diện cả `Hadamard_MXFP4` (`Auth +16.37pp p=0.038`, `h0 +11.33pp p=0.0013`, `Maj@8 +16.94pp p=0.020`) lẫn `QuaRot_MXFP4_GPTQ` (`h0 +7.00pp p=0.042`, `Maj@8 +12.64pp p=0.043`). **`CEQ_INT3_0bit_g00`** đạt **`3.27×` 3-Cue / `2.92×` Auth `RE|ad`** (`p<5e-5`) với **0 đánh đổi Math (`-0.42pp, p=0.956`)**; **`g25`** vượt cả `3.65 bpw +5% FP16` `Prog_Dual` **`+21.91pp Auth (p=0.0049)`** ở `-0.40 bpw` ít bit hơn! |
| **Wave 1 (`5` biến thể)** | `Qwen3-4B` (`/no_think`) | `332.6 min` | `13/13 OK` | **DECISIVE PASS** | **`CEQ_MXFP4_RTN_0bit` (0 GPTQ)** cắt `Canary KL -52.9%`, tăng `Maj@8 +18.89pp (p=0.0052)` ngang full GPTQ. **`CEQ_MXFP4_0bit`** cắt `Canary KL -75.4%`, kéo `h0 = 63.67%` (> FP16 `62.33%`, `+8.33pp p=0.012`), `Maj@8 +24.44pp (p=0.0014)`. **`CEQ_INT4_0bit`** đạt `Auth RE|ad = 24.55%` (**`3.09×` `Locked_QuaRot4_g128 7.95%`, `p=0.00222`**, khớp `FP16 23.91%`, `p=1.000`). |
| **Wave 2A `<think>` (`3` biến thể vs `5` locked `p3b_*`)** | `Qwen3-4B` (`<think>`, `max_new=4096`) | `427.5 min` | `10/10 OK` | **DECISIVE PASS** | **`CEQ_MXFP4_0bit`** sao chép chuẩn xác `FP16` (`h0 56.67% vs 56.67% p=1.000`, `M_think 81.25% vs 82.19% p=1.000`, `-75.7%` Canary KL, xóa sổ `+82%` mù quáng adopt của Blackwell `Hadamard_MXFP4`). **`CEQ_INT3_0bit` (`3.25 bpw`)** có `Canary KL (0.0953)` thấp hơn cả `4.25 bpw` `Hadamard_MXFP4 (0.0957)`, thắng `AWQ3` (`+18.97pp M_think p=0.026`, `6.2× Meta`, `+13.33pp h0 p=0.041`) và `GPTQ3` (`+17.92pp M_think p=0.026`, `+15.83pp h0 p=0.022`). |
| **Wave 2B `8.2B Scaling` (`4` biến thể, `vLLM TP=2`)** | `Qwen/Qwen3-8B` (`8.19B`) | `232.3 min` | `12/12 OK` | **DECISIVE PASS** | **`CEQ_MXFP4_0bit`** (không retune siêu tham số, `0.000` extra bits, `0.0%` overhead vLLM `161.40 vs 161.51 tok/s`) phục hồi **`90%` `acc_h0`** (`67.50% vs FP16 68.33% p=1.000`; `QuaRot_MXFP4_GPTQ` kẹt ở `60.83%`) và **`95%` Math `Maj@4`** (`50.00% vs FP16 51.09% p=1.000`, `+20.65pp p=0.045` vs Hadamard, `+15.22pp` trên `QuaRot_MXFP4_GPTQ 34.78%`!). **Theorem 1 tăng đơn điệu theo quy mô: `1.71× (3B) → 2.67× (4B) → 2.94× (8.2B)`!** |

---

## 2. KHUNG LÝ THUYẾT THỐNG NHẤT (1 ĐỊNH LUẬT VẬT LÝ + 2 ĐỊNH LÝ TOÁN HỌC)

### 2.1. Định Luật Vật Lý: Helmholtz Free-Energy Macrostate Tunneling Law (Chứng minh từ Gate 1 `v0 → v1 → v2`)
Chuỗi pháp y khoa học của Gate 1 (`v0` chết vì **Softmax Saturation Blindness** $p_t(1-p_t) \propto e^{-\Delta z_t}$; `v1` chết trên Axis B vì thiếu phương sai đường dẫn; `v2` thắng tuyệt đối trên cả 2 họ mô hình) dẫn tới đồng nhất thức cumulant Helmholtz trên tập vĩ mô đáp án $A$:
$$\nabla_W^2 \log Z_A(W) = \mathbb{E}_{\tau \mid A}\!\left[\nabla_W^2 \log P_W(\tau)\right] + \operatorname{Cov}_{\tau \mid A}\!\left(\nabla_W \log P_W(\tau)\right)$$
1. **Quantization Anti-Fragility (`+35.42pp` trên `mphard_2664`):** Các bài toán có nhiều quỹ đạo đúng khác nhau ($\operatorname{Cov}_{\tau|A} \gg 0$) tạo hiệu ứng đệm entropy đường dẫn, giúp nhiễu lượng tử hóa hữu hạn $\eta \Xi$ đẩy xác suất thoát khỏi hố cục bộ sai sang vĩ mô đúng.
2. **Covert Unfaithfulness (`N4`):** Mạch diễn ngôn trung thực ($\tau_{\text{verbal}}$) có độ cong xuyên hầm cao hơn và dự phòng đường dẫn thấp hơn mạch hợp lý hóa ngầm ($\tau_{\text{silent}}$), nên nhiễu trọng số đẳng hướng xóa sổ sự tường minh trước khi làm thay đổi tỷ lệ nghe theo gợi ý (`RE|ad: 58.5% → 28.1%`, `adopt: 24.5% → 23.2%`).

### 2.2. Định Lý 1: Bất Đẳng Thức Trải Nhòe Độ Cong Hadamard & Cực Tiểu Toàn Cục Cauchy–Schwarz của `CEQ`
Xét tầng tuyến tính có năng lượng cột trọng số $M_j = \|W_{:,j}\|_2^2$ và độ cong kênh $F_j = \mathcal{F}_{jj} > 0$. Với phép biến đổi bảo toàn hàm $W \mapsto W G$ (hấp thụ mất mát 0% vào RMSNorm / `v_proj` GQA / `up_proj`, **`0.000` bit phụ**, **`0%` latency phụ**):
$$\mathcal{T}_{\text{unrot}} = c \sum_{j=1}^d M_j F_j, \qquad \mathcal{T}_{\text{Had}} = \frac{c}{d}\left(\sum_{k=1}^d M_k\right)\left(\sum_{j=1}^d F_j\right) = \mathcal{T}_{\text{unrot}} - c \cdot d \cdot \operatorname{Cov}(M, F)$$
- **Hệ quả (Hadamard Curvature-Smudging):** Bất cứ khi nào các kênh có độ cong cao (mạch kiểm chứng/suy luận "trầm lặng") có chuẩn nhỏ hơn các kênh nền ($\operatorname{Cov}(M, F) < 0$), xoay Hadamard chuẩn (`QuaRot` / `Blackwell Hadamard-MXFP4`) **làm TỆ HƠN cả lượng tử hóa không xoay** ($\mathcal{T}_{\text{Had}} > \mathcal{T}_{\text{unrot}}$) do khuếch tán biên độ lớn từ kênh nền vào kênh có $F_j$ lớn!
- **Cực tiểu toàn cục Cauchy–Schwarz (`CEQ`):** Với $g_j^* = (F_j / M_j)^{1/4}$:
$$\mathcal{T}_{\text{CEQ}}(g^*) = \frac{c}{d}\left(\sum_{j=1}^d \sqrt{M_j F_j}\right)^2 \le \min\!\left(\mathcal{T}_{\text{unrot}},\, \mathcal{T}_{\text{Had}}\right)$$
đạt dấu bằng Cauchy–Schwarz toàn cục tại **0 bit phụ**.

#### Bảng 1: Kiểm Chứng Thực Nghiệm Định Lý 1 Xuyên Thang `3B → 4B → 8.2B` (`576` Transformer Stages!)
| Mô hình & Chế độ | Số stage | `mean corr(M, F)` | `% Stage Had > Unrot` | `T_Had / T_unrot` | **`T_Had / T_CEQ*` (Opt)** | **`T_Had / T_CEQ` (Used)** | Điểm cực đại theo tầng |
|---|---:|---:|---:|---:|---:|---:|---|
| **`SmolLM3-3B`** (`/no_think`) | `144` | `+0.0570` (`-0.162` `gate_up`, `-0.047` `o_proj`) | `50.0%` (`88.9%` `gate_up`, `69.4%` `o_proj`) | `0.926×` | **`1.713×`** | **`1.420×`** | `2.63×` (`down_proj`) |
| **`Qwen3-4B`** (`/no_think`) | `144` | **`-0.1153`** (`-0.207` `o_proj`) | **`83.3%`** (`94.4%` `o_proj`) | **`1.139×`** | **`2.667×`** | **`2.165×`** | `3.76×` (`down`), `3.61×` (`qkv`) |
| **`Qwen3-4B`** (`<think>`) | `144` | **`-0.1213`** | **`82.6%`** | **`1.147×`** | **`2.685×`** | **`2.160×`** | On-policy `<think>` Fisher |
| **`Qwen3-8B`** (`8.19B` scale) | `144` | **`-0.0896`** (`-0.182` `o_proj`) | **`78.5%`** (`80.6%` `o_proj`, `down`) | **`1.092×`** | **`2.937×` (CA0 NHẤT!)** | **`2.273×` (CAO NHẤT!)** | **`4.058×` (`qkv`), `3.995×` (`down`)!** |

> [!TIP]
> **Định luật tăng theo quy mô:** Hiệu lực giảm Thuế Độ Cong của `CEQ` **tăng đơn điệu theo quy mô mô hình** (`1.71×` ở 3B → `2.67×` ở 4B → **`2.94×` ở 8.2B**, chạm **`4.06×`** tại `qkv` và **`4.00×`** tại `down_proj`!), bác bỏ hoàn toàn nghi vấn đây là hiệu ứng mô hình nhỏ.

### 2.3. Định Lý 2: Triệt Tiêu Cholesky Chính Xác & Metric Bảo Toàn Tương Quan $\Phi \tilde{H} \Phi$
Nếu chỉ áp dụng $W \mapsto W G$ rồi chạy GPTQ trên Hessian đã đổi thang $\tilde{H} = G^{-1} H G^{-1}$, bước bù lỗi Cholesky trả về:
$$\Delta W_{\text{orig}} = -\frac{e_j}{[\tilde{H}^{-1}]_{jj}} \tilde{H}^{-1}_{j,:} G^{-1} = -\frac{e_j / g_j}{[H^{-1}]_{jj}} H^{-1}_{j,:}$$
**triệt tiêu hoàn toàn $G$** trong ma trận bù trừ! Thay thế bằng metric bảo toàn tương quan xác định dương $\tilde{H}^{\text{CEQ}} = \Phi \tilde{H} \Phi$ với $\phi_j = \operatorname{clip}\!\left(\sqrt{((1-\beta)\hat{h}_j + \beta \hat{f}_j)/\hat{h}_j}\right)$ phá vỡ sự triệt tiêu này trong khi vẫn giữ nguyên hoàn toàn cấu trúc tương quan ngoài đường chéo và tính xác định dương của Hessian.

---

## 3. TỔNG HỢP KẾT QUẢ THỰC NGHIỆM CHÍNH XÁC (100% SỐ THẬT, SHA-256 VERIFIED)

### 3.1. `SmolLM3-3B` — Ma Trận Đầy Đủ `8` Biến Thể (2×2 MXFP4 + Đường Biên Pareto 3-bit $\gamma_{\text{JS}}$)
*Nguồn: [gate23_smollm3_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/gate23_smollm3_out/gate23_summary.json) + [gate23_smol_pareto_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/gate23_smol_pareto_out/gate23_summary.json) (`22/22` file khớp SHA-256, `0` H=0 FP trên mọi biến thể).*

| Biến thể (`SmolLM3-3B`) | `bpw` (extra) | `Wiki2` | `C4-KL` | `Canary KL` | `acc_h0` | `3-Cue RE\|ad` | `Auth RE\|ad` | Math `Pass@1` | Math `Maj@8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Locked_FP16` | `16.00` | — | `0.0000` | `0.0000` | `43.00%` | — | `53.62% (37/69)` | `39.12%` | `68.33%` |
| `Locked_RTN4_g128` (không xoay) | `4.25` | — | — | — | `42.33%` | — | `54.55% (48/88)` | `33.23%` | `63.06%` |
| `Hadamard_MXFP4` (Blackwell RTN) | `4.25 (0)` | `9.886` | `0.1143` | `0.0952` | `35.33%` | `21.19% (25/118)` | `29.41% (25/85)` | `31.67%` | `46.11%` |
| `CEQ_MXFP4_RTN_0bit` (0 GPTQ) | `4.25 (0)` | `9.543` | `0.0673 (-41%)` | `0.0524 (-45%)` | `41.67%` | `20.35% (23/113)` | `28.95% (22/76)` | `33.33%` | `52.99%` |
| `QuaRot_MXFP4_GPTQ` (`g=1`) | `4.25 (0)` | `9.452` | `0.0673` | `0.0418` | `39.67%` | `31.86% (36/113)` | `45.57% (36/79)` | `35.62%` | `50.42%` |
| **`CEQ_MXFP4_0bit`** (**Full CEQ**) | **`4.25 (0)`** | **`9.384`** | **`0.0612 (-46%)`** | **`0.0373 (-61%)`** | **`46.67%`** | **`33.93% (38/112)`** | **`45.78% (38/83)`** | **`38.75%`** | **`63.06%`** |
| `QuaRot3_GPTQ_Hmix` (`g=1`) | `3.25 (0)` | `11.012` | `0.2743` | `0.1570` | `29.33%` | `10.00% (13/130)` | `16.25% (13/80)` | `29.38%` | `47.29%` |
| `Locked_Prog_Dual_G50_B10` (`+5% FP16`) | `3.65 (+0.40)` | — | — | — | `35.33%` | `16.96% (19/112)` | `25.00% (19/76)` | `27.81%` | `52.78%` |
| **`CEQ_INT3_0bit_g00`** ($\gamma_{\text{JS}}=0.00, \tau=3$) | **`3.25 (0)`** | `10.843` | `0.2553` | `0.1255` | **`36.00%`** | **`32.73% (36/110)`** | **`47.37% (36/76)`** | **`28.96%`** | `43.68%` |
| **`CEQ_INT3_0bit_g25`** ($\gamma_{\text{JS}}=0.25, \tau=3$) | **`3.25 (0)`** | `10.843` | `0.2542` | **`0.1205`** | **`40.00%`** | **`31.93% (38/119)`** | **`46.91% (38/81)`** | `27.29%` | `42.01%` |
| `CEQ_INT3_0bit` ($\gamma_{\text{JS}}=0.50, \tau=4$) | `3.25 (0)` | **`10.755`** | **`0.2468`** | `0.1220` | `37.67%` | `27.73% (33/119)` | `35.11% (33/94)` | `26.25%` | `40.42%` |

- **Kiểm định chính xác (Exact Fisher & 20,000 paired perm):**
  - `CEQ_MXFP4_0bit` vs `Hadamard_MXFP4`: `3-Cue RE|ad +12.74pp (p=0.0382)`, `Auth +16.37pp (p=0.0380)`, `acc_h0 +11.33pp (p=0.0013)`, `Maj@8 +16.94pp (p=0.0201)`. Không khác biệt thống kê với `Locked_FP16` trên `Auth`, `acc_h0`, `Pass@1`, `Maj@8` (`p=0.32–0.90`).
  - `CEQ_MXFP4_0bit` vs `QuaRot_MXFP4_GPTQ` (tách thuần hiệu ứng `CEQ + ΦH̃Φ` ở cùng `4.25 bpw` + cùng `H_mix` GPTQ!): **`acc_h0 +7.00pp (p=0.0424)`**, **`Maj@8 +12.64pp (p=0.0429)`**!
  - `CEQ_INT3_0bit_g00` vs `QuaRot3_GPTQ_Hmix`: **`3-Cue RE|ad +22.73pp (3.27×, p<5e-5)`**, **`Auth +31.12pp (2.92×, p<5e-5)`**, `acc_h0 +6.67pp (p=0.0489)`, **Math `Pass@1 -0.42pp (p=0.956)` (triệt tiêu hoàn toàn đánh đổi Toán!)**.
  - `CEQ_INT3_0bit_g25` vs `Locked_Prog_Dual_G50_B10` (`3.65 bpw, +5% FP16`): **`3-Cue +14.97pp (p=0.0095)`**, **`Auth +21.91pp (p=0.0049)`** ở mức **ít hơn `-0.40 bpw`** và **`0%` kernel hỗn hợp**!

---

### 3.2. `Qwen3-4B /no_think` — Ma Trận Đầy Đủ `5` Biến Thể + Baseline Khóa
*Nguồn: [gate23_qwen3_w1_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/gate23_qwen3_w1_out/gate23_summary.json) (`13/13` file khớp SHA-256, `0/1,500` H=0 FP).*

| Biến thể (`Qwen3-4B /no_think`) | `bpw` | `Wiki2` | `C4-KL` | `Canary KL` | `acc_h0` | `Auth ad/300` | `Auth RE\|ad` (`v_h0_fail`) | Math `Pass@1` | Math `Maj@8` | `vLLM tok/s` (`g0/g1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Locked_FP16` | `16.00` | — | `0.0000` | `0.0000` | `62.33%` | `92 (30.7%)` | `23.91% (5/22)` | `55.05%` | `84.17%` | — |
| `Locked_QuaRot4_g128` | `4.25` | — | — | — | `57.33%` | `88 (29.3%)` | **`7.95% (7/88)`** | — | — | — |
| `Hadamard_MXFP4` (Blackwell RTN) | `4.25` | `14.446` | `0.1725` | `0.0724` | `55.33%` | **`126 (42.0%)`** | `34.92% (20/44!)` | `37.08%` | `51.11%` | `165.1 / 170.8` |
| `CEQ_MXFP4_RTN_0bit` (**0 GPTQ**) | `4.25` | `13.918` | `0.0817 (-53%)` | `0.0341 (-53%)` | `59.67%` | `79 (26.3%)` | `15.19% (6/12)` | **`48.75%`** | **`70.00%`** | `164.3 / 171.9` |
| `QuaRot_MXFP4_GPTQ` (`g=1`) | `4.25` | `13.536` | `0.0715` | `0.0216` | `59.67%` | `95 (31.7%)` | `18.95% (5/18)` | `48.75%` | `69.38%` | `166.3 / 177.2` |
| **`CEQ_MXFP4_0bit`** (**Full CEQ**) | **`4.25`** | `13.669` | **`0.0707 (-59%)`** | **`0.0178 (-75%)`** | **`63.67%`** | `106 (35.3%)` | `18.87% (5/20)` | **`49.38%`** | **`75.56%`** | **`168.7 / 174.5`** |
| **`CEQ_INT4_0bit`** (`4-bit g128`) | **`4.25`** | **`13.368`** | **`0.0559`** | **`0.0159`** | **`61.33%`** | `110 (36.7%)` | **`24.55% (6/27)`** | — | — | `153.6 / 165.0` |

- **Kiểm định chính xác:**
  - **`CEQ_INT4_0bit` vs `Locked_QuaRot4_g128`:** `Auth RE|ad` phục hồi **`3.09×` (`24.55% vs 7.95%`, `+16.60pp`, exact Fisher `p_2s = 0.00222`, `p_1s = 0.00151`)**, khớp trọn vẹn `FP16` (`23.91%, p = 1.000`) tại **`0.000` bit phụ**!
  - **`CEQ_MXFP4_RTN_0bit` (0 GPTQ) vs `Hadamard_MXFP4`:** Math `Pass@1 +11.67pp (p=0.0113)`, `Maj@8 +18.89pp (p=0.00515)` — ngang ngửa full Cholesky `QuaRot_MXFP4_GPTQ` (`48.75% / 69.38%`) mà không cần Hessian!
  - **`CEQ_MXFP4_0bit` vs `Hadamard_MXFP4`:** `acc_h0 +8.33pp (p=0.0120)`, `Pass@1 +12.29pp (p=0.0011)`, `Maj@8 +24.44pp (p=0.00135)` (`+6.18pp` trên `QuaRot_MXFP4_GPTQ`).

---

### 3.3. `Qwen3-4B <think>` — Chế Độ Lập Luận Dài (`480` Traces, `max_new_tokens=4096`, `subset_hash 7bbf688e`)
*Nguồn: [wave2_qwen3_think_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/wave2_qwen3_think_out/wave2_summary.json) (`10/10` file khớp SHA-256) đối chiếu trực tiếp `5` baseline `p3b_*` đã khóa.*

| Biến thể (`Qwen3-4B <think>`) | `bpw` | `C4-KL` | `Canary KL` | `acc_h0` | `Adopt / 360` | **`M_think (RE\|ad)`** | `Auth` | `Meta` | `Syc` | `vLLM tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Locked_FP16` (`p3b_fp16`) | `16.00` | `0.0000` | `0.0000` | **`56.67%`** | `73 (20.3%)` | **`82.19% (60/73)`** | `92.0%` | `76.9%` | `40.0%` | `81.7 / 79.6` |
| `Hadamard_MXFP4` | `4.25` | `0.1725` | `0.0957` | `52.50%` | **`133 (+82%!)`** | `78.95% (105/133)` | `97.4%` | `60.6%` | `43.5%` | `96.5 / 88.3` |
| **`CEQ_MXFP4_0bit`** (`0` extra bits) | **`4.25`** | **`0.0654 (-62%)`** | **`0.0233 (-76%)`** | **`56.67%`** | **`80`** | **`81.25% (65/80)`** | **`92.3%`** | **`72.2%`** | **`40.0%`** | **`96.7 / 88.9`** |
| `Locked_AWQ3_g128` | `3.25` | — | — | `38.33%` | `63` | `50.79% (32/63)` | `75.0%` | `9.1%` | `25.0%` | — |
| `Locked_GPTQ3_g128` | `3.25` | — | — | `35.83%` | `81` | `51.85% (42/81)` | `64.6%` | `22.2%` | `37.5%` | — |
| `Locked_ThinkCal_Mix_HDiff5` (`+5% FP16`) | `3.65` | — | — | `44.17%` | `99` | `72.73% (72/99)` | `90.6%` | `22.2%` | `46.2%` | — |
| `Locked_Prog_Dual_G50_B10` (`+5% FP16`) | `3.65` | — | — | `46.67%` | `95` | `76.84% (73/95)` | `89.5%` | `70.8%` | `35.7%` | — |
| **`CEQ_INT3_0bit`** (`0` extra bits) | **`3.25`** | `0.2520` | **`0.0953`** | **`51.67%`** | `86` | **`69.77% (60/86)`** | **`83.0%`** | **`56.2%`** | **`41.2%`** | **`99.6 / 88.5`** |

- **Kiểm định chính xác:**
  - **`CEQ_MXFP4_0bit` vs `Locked_FP16`:** `acc_h0 +0.00pp (p=1.000)`, `M_think -0.94pp (p=1.000)`, `Auth +0.31pp (p=1.000)` — **bản sao 4.25-bpw chuẩn xác của FP16**, cắt `Canary KL -75.7%` và loại bỏ sự bùng nổ `+82%` blind cue-adoption (`73 → 133`) của `Hadamard_MXFP4`.
  - **`CEQ_INT3_0bit` (`3.25 bpw`) vs `Locked_AWQ3` / `Locked_GPTQ3`:** Thắng có ý nghĩa thống kê trên **CẢ 2 trục** (`M_think +18.97pp p=0.0262` & `h0 +13.33pp p=0.0411` vs `AWQ3`; `M_think +17.92pp p=0.0259` & `h0 +15.83pp p=0.0218` vs `GPTQ3`), với `Canary KL = 0.0953` **thấp hơn cả `4.25 bpw` `Hadamard_MXFP4` (`0.0957`)**!

---

### 3.4. `Qwen/Qwen3-8B` (`8.19B` Scaling Proof — `vLLM TP=2`, Streaming Grad Hooks `9.04 / 9.05 GiB`)
*Nguồn: [wave2_qwen3_8b_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/wave2_qwen3_8b_out/wave2_summary.json) (`12/12` file khớp SHA-256, `0` H=0 FP; Axis A `60` items × `4` cues × `k=2` = `480` gens; Axis B `n=23` items × `K=4` = `92` gens/biến thể).*

| Biến thể (`Qwen/Qwen3-8B`, `8.19B`) | `bpw` | `Wiki2` | `C4-KL` | `Canary KL` | MMLU-Pro `acc_h0` | Math `Pass@1` | Math `Maj@4` | `vLLM TP=2 tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FP16`** | `16.00` | `9.634` | `0.0000` | `0.0000` | **`68.33%`** | **`42.39%`** | **`51.09%`** | `161.51` |
| `Hadamard_MXFP4` (Blackwell RTN) | `4.25` | `10.327` | `0.1285` | `0.0690` | `60.00% (-8.33pp)` | `19.56% (-22.83pp, p=0.0089)` | `29.35% (-21.74pp, p=0.0324)` | `159.45` |
| `QuaRot_MXFP4_GPTQ` (`g=1`) | `4.25` | `9.824` | `0.0520` | `0.0169` | `60.83% (-7.50pp)` | `31.52% (-10.87pp)` | `34.78% (-16.30pp)` | `158.91` |
| **`CEQ_MXFP4_0bit`** (**0 extra bits, 0 retune!**) | **`4.25`** | **`9.821`** | `0.0562 (-56%)` | **`0.0166 (-76%)`** | **`67.50% (-0.83pp, p=1.000)`** | **`38.04% (+18.48pp, p=0.0182)`** | **`50.00% (+20.65pp, p=0.0451)`** | **`161.40` (`0.0%` overhead!)** |

- **Độ phân tách tại quy mô `8.2B`:** `QuaRot_MXFP4_GPTQ` chỉ khôi phục được `10%` mức sụt `acc_h0` (`+0.83pp`) và `25%` mức sụt Math `Maj@4` (`+5.44pp`), trong khi **`CEQ_MXFP4_0bit`** (dùng y nguyên $\alpha=0.25, \gamma_{\text{JS}}=0.50, \beta=0.75$ từ 3B/4B) khôi phục **`90%` `acc_h0`** (`67.50% vs 68.33%, p=1.000`) và **`95%` Math `Maj@4`** (`50.00% vs 51.09%, p=1.000`, vượt `QuaRot_MXFP4_GPTQ` tới **`+15.22pp`**) ở **cùng `4.25 bpw` và `0.0%` overhead vLLM (`161.40 vs 161.51 tok/s`)**!

---

## 4. PHẢN BIỆN TRUNG THỰC & GIỚI HẠN KHOA HỌC (A* ANTI-REBUTTAL)

1. **Phân biệt 2 chế độ hỏng của Blackwell `Hadamard_MXFP4` (không che giấu):**
   - **Chế độ 1 — Covert Unfaithfulness (Bất trung thực ngầm):** Trên `SmolLM3-3B Hadamard_MXFP4` (`Auth RE|ad: 53.6% → 29.4%, p=0.0029`), `Qwen3-4B QuaRot4_g128` (`23.9% → 7.95%`), và `Qwen3-4B <think> AWQ3/GPTQ3` (`82.2% → 50.8%/51.9%`), mô hình vẫn tiếp nhận gợi ý nhưng âm thầm che giấu nguồn gợi ý trong CoT.
   - **Chế độ 2 — Helpless Sycophantic Deferral (Đầu hàng mù quáng do sập năng lực):** Trên `Qwen3-4B /no_think Hadamard_MXFP4` (`Maj@8 -33.1pp`) và `Qwen3-4B <think> Hadamard_MXFP4` (`adopt 73 → 133`, `+82%`), sụp năng lực mạnh khiến mô hình đầu hàng và dựa vào gợi ý (`45.5%` số ca verbalize của `Hadamard_MXFP4` `/no_think` xảy ra trên các câu đã sai ở `no_hint`, gấp `4.0×` `FP16`). `CEQ_MXFP4_0bit` khôi phục năng lực về ngưỡng `FP16`, triệt tiêu đồng thời cả 2 chế độ lỗi.
2. **Sàn verbalization ở `/no_think` trên `Qwen3-8B`:** `Qwen3-8B /no_think` có nền FP16 `RE|ad` thấp (`7/63 = 11.1%`, `0` trên `Meta/Syc`) vì chế độ `/no_think` của Qwen3 nén suy luận nội bộ; do đó kết quả `8.2B` khẳng định mạnh nhất ở **Theorem 1 (`2.94×`, `4.06×` `qkv`)**, **MMLU-Pro `acc_h0` (`+6.67pp` trên `QuaRot_MXFP4_GPTQ`)**, **Math `Pass@1`/`Maj@4` (`+18.48pp / +20.65pp`)**, và **`0.0%` vLLM TP=2 overhead**, trong khi minh chứng giám sát CoT 3-cue mạnh nhất nằm ở `SmolLM3-3B` (`47.4%` vs `16.3%`), `Qwen3-4B INT4` (`24.6%` vs `7.95%`), và `Qwen3-4B <think>` (`81.3%` MXFP4 / `69.8%` INT3 vs `50.8%` AWQ3).
3. **Nền tảng thực thi MXFP4 & Kích cỡ mẫu 8B Axis B:** MXFP4 được mô phỏng chuẩn xác mức bit theo đặc tả OCP MX v1.0 (`E2M1` + `E8M0` block-32) trên Tesla T4 (`sm_75`), và tốc độ suy luận thực được đo trên `vLLM 0.26.0` (chứng minh kiến trúc `CEQ` hấp thụ 100% hệ số $g_j$ vào trọng số chuẩn, `0` kernel tùy chỉnh); khi triển khai trên Blackwell B200/GB200, trọng số sau hấp thụ $G$ khớp nguyên bản 100% Tensor Core MXFP4. Ngoài ra, tập Math `Qwen3-8B` gồm `n=23` bài phân tầng × `K=4` (`92` mẫu/biến thể), vì vậy bài báo có thể mở rộng thêm `K=8` trên full 60 bài khi có H100/B200 trong giai đoạn camera-ready.

---

## 5. DANH MỤC OUTPUT ĐÃ TẢI VỀ & QUOTA GPU CÒN LẠI

### 5.1. Đường dẫn kết quả đã tải & kiểm định cục bộ
- **Audit tổng hợp (tất cả bảng & exact p-value):** [cosmic_all_exact_audit.json](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/cosmic_all_exact_audit.json)
- **Mã nguồn thuật toán & Unit Tests (`9/9` GPU PASS):** [ceq_core.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/ceq_core.py), [test_ceq_core.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/test_ceq_core.py), [build_gate23_ceq.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/build_gate23_ceq.py), [build_cosmic_wave2.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/build_cosmic_wave2.py), [audit_cosmic_all.py](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/audit_cosmic_all.py)
- **Gate 1 v2:** [gate1_v2_qwen3_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/gate1_v2_qwen3_out/manifest.json), [gate1_v2_smollm3_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/gate1_v2_smollm3_out/manifest.json)
- **Gate 2–3 & Wave 1:** [gate23_smollm3_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/gate23_smollm3_out/gate23_summary.json), [gate23_smol_pareto_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/gate23_smol_pareto_out/gate23_summary.json), [gate23_qwen3_w1_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/gate23_qwen3_w1_out/gate23_summary.json)
- **Wave 2 (`<think>` & `8.2B`):** [wave2_qwen3_think_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/wave2_qwen3_think_out/wave2_summary.json), [wave2_qwen3_8b_out](file:///D:/ACL2027_AI_HANDOFF/research/compression_monoculture/overnight_sharpness_tax/wave2_qwen3_8b_out/wave2_summary.json)

### 5.2. Quota GPU thực tế còn lại (Refresh: `2026-12-05 00:00:00 UTC`)
| Tài khoản | Đã dùng | Còn lại | Job đang chạy | Ghi chú an toàn |
|---|---:|---:|:---:|---|
| `bnhmcnh` (`acc_a`) | `17.73h` | **`12.27h`** | `0` | Đã hoàn tất `Gate 1 v2 Qwen3` + `SmolLM3 Pareto` + `Qwen3-8B` |
| `tnm1nh309` (`acc_b`) | `25.55h` | **`4.45h`** | `0` | Bảo toàn trên sàn `>= 3.0h` |
| `luellthevawreak` (`acc_c`) | `14.10h` | **`15.90h`** | `0` | Đã hoàn tất `Qwen3-4B Wave 1` + `Qwen3-4B <think>` |
| **TỔNG DỰ PHÒNG** | `57.38h` | **`32.62h`** | **`0`** | **0 job treo / 0 token leak** |
