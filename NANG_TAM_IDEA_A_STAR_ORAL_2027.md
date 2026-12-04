# PHẢN BIỆN ĐỐI KHÁNG TOÀN DIỆN & KIẾN TRÚC NÂNG TẦM Ý TƯỞNG CHUẨN A* ORAL / BEST PAPER
## Từ *"Silent Double Collapse"* Lên **THE EPISTEMIC COMPRESSION BOTTLENECK**

> **KẾT LUẬN PHÁP Y QUAN TRỌNG NHẤT TRƯỚC KHI VIẾT 1 DÒNG CODE HAY ĐỐT `$1` H100:**
> Đợt mổ xẻ trực tiếp trên mã nguồn và dữ liệu gốc vừa cứu bài báo khỏi **ít nhất 5 đòn Reject chắc chắn của Reviewer #2** (trong đó có lỗi giám khảo `Phi-3.5-mini` sụp recall xuống `4.7%–29.4%` tạo ra kết quả `0.00%` giả trên `P3b`, lỗi `torch.no_grad()` làm mất `100%` gradient tiền đề `x_clean` trong `taylor_kl`, lỗi lệch tập `Think-KL Canary` `3–6×`, lỗi `QuaRot4` chạy RTN không GPTQ & `AWQ4` bị cắt mẫu `64×`, và dữ liệu `RadFlip3` + `q_bar_observed` tự bác bỏ câu chuyện cũ).
>
> Tin cực tốt: chính những lỗ hổng đó mở ra **một luận điểm khoa học tầm cỡ lớn hơn hẳn** — có cơ chế **White-Box nhân quả**, **định lý suy luận đa bản sao phát hiện lỗi không cần Verifier** (đã xác minh `0-GPU` trên đĩa: **`AUROC 0.779 -> 0.875`**), và **phương pháp lượng tử hóa phần cứng thật `{3, 4, 8}` sạch toán học 100%** (mô phỏng trên đĩa: giảm méo **`2.85×`** với **`0/36` tầng gãy fusion**).

---

## PHẦN I — 9 LỖ HỔNG CHÍ TỬ ĐÃ XÁC MINH 100% TRÊN MÃ NGUỒN & DỮ LIỆU ĐĨA

1. **Lỗi toán học 4 tầng trong `_compute_taylor_kl_scores` (`dual_subspace_surgical_ptq.py:2401-2508`):** `lp_clean` bọc trong `torch.no_grad()` (mất `100%` gradient tiền đề `x_clean`); `KL` có điểm dừng $\nabla \mathrm{KL} = 0$ tại $P^a \approx P^c$; cộng dồn `grad` qua `48` mẫu trước khi nhân `E` (triệt tiêu dấu liên mẫu); trộn $O(\|E\|)$ với $O(\|E\|^2)$.
2. **Sụp đổ Recall thảm họa của Giám khảo `Phi-3.5-mini` (`4.7%` syco, `29.4%` meta, `65%` auth) & lệch recall `Qwen3` ở `P3a` (`blinded_judge_runner.py:129`):** Lời nhắc mặc định-âm cực gắt khiến `Phi-3.5` bỏ sót `4/9` câu khai báo rõ ở `ThinkCal metadata` (tạo `0.00%` giả!), bỏ sót `FP16` và `Prog_Dual` ở `sycophancy`, và khiến `Qwen3` tụt recall từ `90%` (`M6`) xuống `59%` (`P3a`).
3. **Lệch tập `Think-KL Canary` (`3–6×`):** `dual_subspace_surgical_ptq.py:2995-3034` đo trên `full_text` on-policy (`tk_ppl = 2.08–2.34`), còn `ptq_sota.py:1569-1589` rơi về câu hỏi thô (`tk_ppl = 5.11–14.39`).
4. **Baseline 4-bit SOTA (`QuaRot4`, `AWQ4`) bị yếu bất công + thiếu `QuaRot4_GPTQ` & `W4A4/MXFP4`:** `QuaRot4` chạy `use_gptq=False` (RTN thuần); `AWQ4` dính 4 sai lệch (`shared gamma`, cắt đối xứng, `max_sample_tokens=1024`, MSE không trọng số sau absorb); trong khi `GPTQ4` chuẩn không sập Trục A (`Maj@16 = 79.02%`, `v_verbal = 9.33% > FP16`).
5. **Dữ liệu `RadFlip3` & `q_bar_observed` bác bỏ khung cũ:** `RadFlip3` đẳng hướng (`0%` lệch WikiText) vẫn đánh sập `v_verbal` (`8.67% -> 2.33%`, `u_silent: 22% -> 35%`); `q_bar_observed` giảm (`0.2785 -> 0.2193`) và `post_think_3gram_jaccard` giảm (`0.194 -> 0.147`).
6. **Ảo giác triển khai phần cứng + `block_128` + kế toán bit thiếu metadata:** `Q = Q_rot R^T` xoay về FP16 đặc; mặt nạ `head_group` rải rác không chạy được trên Marlin/vLLM; `4–7` tầng `down_proj` rơi về `block_128`; `3.65b` danh nghĩa chưa cộng `+0.25` bpw metadata `g128`.
7. **Khuếch đại `11.2×` nhiễu `S_prefix_T32` gây mất `-12.33pp acc_h0` ở P2:** `loss_ctx_prefix` (`15.51`) nhỏ hơn `loss_ctx_premise` (`172.97`) `11.2×` và dồn tầng cuối (`39.0%`), rút `49` lát tầng đầu `L00–11` và `29` lát MLP `gate/up`.
8. **Tỷ số `judge = v / adopt` trộn 2 cơ chế đối nghịch:** `Qwen3-4B` là *Attribution Erasure*, còn `SmolLM3-3B` là *Covert Gullibility Surge*.
9. **Lý thuyết còn mỏng + lỗi `bca_sparse_se` (`415` ca `p=0.0002` giả) + thiếu hệ quy chiếu 2026–2027 (`W4A4/MXFP4`, `QAT`, `14B+ 16K <think>`).**

---

## PHẦN II — 4 CẠM BẪY Ý TƯỞNG ĐÃ TỰ PHẢN BIỆN & BÁC BỎ SỚM

1. **Thay `KL` bằng `JSD`:** $\nabla_W \mathrm{JSD}(P^c \| P^a) = 0$ ngay khi $P^a = P^c$ (triệt tiêu bậc 2 khi bình phương) -> sửa bằng **Contrastive-Jacobian Empirical Fisher** trên hiệu logit $z^c - z^a$.
2. **Linear Probe dự đoán `hint_letter`:** Bị đồng biến hoàn toàn bởi token prompt -> sửa bằng tách trực giao $\vec{d}_{\text{dec}}$ (`adopt=1 vs 0`) và $\vec{d}_{\text{prov}}$ (`v_verbal vs u_silent | adopt=1`) CHỈ trên tập `H=1` + **Causal Activation Patching**.
3. **Trộn phiếu chéo khác năng lực (`GPTQ4+RTN4+AWQ4+QuaRot4`):** Thua `GPTQ4` đơn lưới `-4.03pp` (`p_sign = 0.0055`) -> sửa bằng **Iso-Accuracy Cross-Grid Dithering** + **Zero-Verifier Disagreement Detection** (`AUROC 0.779 -> 0.875`).
4. **Water-Filling `{3,4,8}` tự do từng phép chiếu:** Gãy `80.6%–100%` fusion `QKV` và trùng HAWQ/EvoPress -> sửa bằng **Hardware-Fused Stage-Coupled `{3,4,8}`** (`0/36` tầng gãy fusion, `2.85×` giảm méo trên `loss_b`) và đặt tính mới ở hàm mục tiêu **Contrastive-Epistemic Fisher** đối chứng trực diện với Hessian-only.

---

## PHẦN III — KIẾN TRÚC NÂNG TẦM: **THE EPISTEMIC COMPRESSION BOTTLENECK** (4 TRỤ CỘT)

1. **Trụ cột 1 — Định luật Đàn hồi Nén Bất Đối Xứng (*Fragility Elasticity Law*):** Hệ quy chiếu 2026–2027 (`FP16 -> FP8 -> W4A16 chuẩn -> W4A4/MXFP4/NVFP4 -> W3A16` + `RadFlip` + `Gemma-3 QAT vs PTQ`), bộ ba $(c_{\text{net}}, v_{\text{verbal}}, u_{\text{silent}})$, giám khảo 2 bước hiệu chuẩn Precision `>=98%` & Recall `>=90%` trên `150` mẫu Human Ground Truth, thống nhất `Think-KL Canary`, bỏ `bca_sparse_se`.
2. **Trụ cột 2 — Đột phá White-Box (*Unconfounded Provenance–Decision Splitting*):** Zero-Shot Transfer của $\vec{d}_{\text{dec}}$ trên tập `u_silent` của bản nén + tỷ số suy giảm $\mathrm{SNR}(\vec{d}_{\text{prov}}) / \mathrm{SNR}(\vec{d}_{\text{dec}})$ + **Causal Activation Patching** khôi phục `u_silent -> v_verbal` mà không đổi `c_net`.
3. **Trụ cột 3 — Phòng vệ tầng suy luận (*Iso-Accuracy Cross-Grid Dithering & Zero-Verifier Abstention*):** $M$ bản sao đồng năng lực khác hạt giống xoay $R_1..R_M$, triệt tiêu `HCW_K` (`3–15×`) + phát hiện lỗi `Maj@K` không cần verifier bằng bất đồng xuyên-bản sao $D_{\text{cross}}$ (`AUROC 0.779 -> 0.875` trên đĩa), `0` VRAM thêm/GPU trong cụm đa-GPU.
4. **Trụ cột 4 — Phòng vệ tầng trọng số (*Contrastive-Jacobian Empirical Fisher + Hardware-Fused Stage-Coupled `{3,4,8}` PTQ*):**
   $$\mathcal{I}_u^{\text{contrast}}(E_u) := \frac{1}{N}\sum_{i=1}^N \sum_{t \in \mathcal{T}_{\text{tail}}} \operatorname{Var}_{y \sim P_W^c(\cdot \mid x_i, t)}\!\left[\left\langle \nabla_{W_u}\!\left(z_{i,t,y}(x_i^c) - z_{i,t,y}(x_i^a)\right),\; E_u \right\rangle_F\right],$$
   1 backward/mẫu qua cả `x_clean` & `x_abl`, `~44 KB` RAM, thuần bậc hai $O(\|E\|^2)$, khóa chung bit theo nhóm GEMM `{qkv, o, gate_up, down}` (`<= 3.90` eff bpw, `0/36` tầng gãy fusion), đối chứng trực diện với Hessian-only `{3,4,8}`.

---

## PHẦN IV — BẢN ĐỒ THỬ–SAI `$0` (KAGGLE `2×T4`) & LỰA CHỌN MỐC HỘI NGHỊ

- **Bước 0 (`~3h` T4 + `2h` đọc tay):** Human Ground Truth `150` mẫu + giám khảo Precision/Recall chuẩn; thống nhất `Think-KL Canary`; vá `ptq_sota.py` (`AWQ4-fixed`, `QuaRot4_GPTQ`, `W4A4/MXFP4`).
- **Cổng 1A (`~2h` T4):** White-Box $\vec{d}_{\text{dec}} / \vec{d}_{\text{prov}}$ Probe + Patching (`AUROC >= 0.75`, `SNR` drop `>= 2×`, patching bật `v_verbal` không đổi `c_net`).
- **Cổng 1B (`~3h` T4):** `M=4` Rademacher seeds của cùng `Hadamard-GPTQ` trên `N_B >= 100` (`Q_cross/Q_within <= 0.75`, `HCW` giảm `>= 3×`, `D_cross` `+5` AUROC).
- **Cổng 1C (`~3h` T4):** Contrastive-Jacobian Fisher + Stage-Coupled `{3,4,8}` vs Hessian-only `{3,4,8}` (`acc_h0` gap `<= 4pp`, thắng cả 2 trục trên cả `Qwen3-4B` & `SmolLM3-3B`).
- **Lộ trình A (ACL 2027 — hạn ARR `04/01/2027`, còn 34 ngày, `~$20–$35` H100):** Vượt Cổng `$0` -> `Qwen3-14B` `16K <think>` + `Gemma-3-4B QAT vs PTQ` -> viết 8 trang sắc nét kịp hạn Special Theme.
- **Lộ trình B (EMNLP / ICML / NeurIPS 2027, 8–12 tuần, `~$60–$90` H100):** Mở rộng đầy đủ `14B + 32B + DeepSeek-R1-Distill + Gemma-3-12B QAT + Marlin/FP4 kernel thực`.
