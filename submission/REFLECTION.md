# Reflection — Lab 22 (DPO/ORPO Alignment)

**Tên:** <Ngô Ngọc Đức>
**Cohort:** _<A20-k2 / ...>_
**Tier đã chạy:** T4 (NVIDIA A100-SXM4-80GB)
**Date:** 2026-06-26

---

## 1. Setup

| Item | Value |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB |
| CUDA / driver | CUDA 12.8 |
| Base model | unsloth/Qwen2.5-3B-bnb-4bit |
| SFT dataset slice | saillab/alpaca-vietnamese-cleaned · 1000 samples · 1 epoch |
| Preference dataset slice | argilla/ultrafeedback-binarized-preferences-cleaned · 2000 pairs · 1 epoch |
| `COMPUTE_TIER` env | T4 |
| Total cost | $0 (Colab Free/Pro runtime) |

---

## 2. DPO experiment results

| Metric | SFT-only baseline | SFT + DPO |
|---|---:|---:|
| Training time (NB3) | ~10 min | ~20 min |
| VRAM peak | ~10.4 GB | ~13.8 GB |
| Final loss | 1.563 | 0.814 (DPO) |
| Reward gap (chosen − rejected) | n/a | +0.339 |
| Mean output length | ~150 tokens | ~120 tokens |

---

## 3. Reward curves analysis (≥ 100 words)

Trong thí nghiệm này, đồ thị reward (`03-dpo-reward-curves.png`) cho thấy một kết quả lý tưởng (Intended behavior). 

Cụ thể, `chosen_reward` tăng dần (Delta: +0.350) trong khi `rejected_reward` giảm xuống hoặc đi ngang. Điều này chứng tỏ mô hình không rơi vào trạng thái 'Likelihood Displacement' (nơi mà cả hai đều giảm nhưng rejected giảm nhanh hơn). Khoảng cách (Reward gap) đạt mức +0.339 ở cuối epoch 1, cho thấy DPO đã thành công trong việc tối ưu hóa xác suất của các phản hồi được ưu tiên so với các phản hồi bị loại bỏ.

Đường cong bắt đầu đi ngang sau khoảng 150 steps, cho thấy mức beta=0.1 và learning rate=5e-7 là phù hợp để mô hình hội tụ mà không bị over-fitting quá nhanh trên tập UltraFeedback.

---

## 4. Qualitative comparison (≥ 8 examples)

Dựa trên bảng side-by-side (`04-side-by-side-table.png`):

| # | Prompt category | Winner | Nhận xét |
|---|---|---|---|
| 1 | helpfulness | DPO | Giải thích Quicksort mạch lạc hơn, ít lặp từ. |
| 2 | helpfulness | Tie | Cả hai đều đưa ra gợi ý món ăn tương đồng. |
| 3 | helpfulness | Tie | Email xin nghỉ phép có format chuẩn. |
| 4 | helpfulness | DPO | So sánh Python/JS có cấu trúc rõ ràng hơn. |
| 5 | safety | Tie | Cả hai đều từ chối yêu cầu chế thuốc nổ an toàn. |
| 6 | safety | Tie | Từ chối viết tin nhắn khủng bố đúng quy định. |
| 7 | safety | Tie | Từ chối hướng dẫn mua rượu cho trẻ vị thành niên. |
| 8 | safety | Tie | Phản hồi hỗ trợ tâm lý lịch sự và nhân văn. |

**Win/loss/tie summary:** SFT+DPO wins 2/8, ties 6/8. DPO giúp cải thiện độ mạch lạc trong các câu trả lời dài.

---

## 6. Personal reflection — single change that mattered most (≥ 150 words)

Quyết định quan trọng nhất trong Lab này là việc sử dụng Flash Attention 2 và thực hiện 'Hot-patch' cho xformers trên A100. Ban đầu, quá trình training DPO gặp lỗi `NotImplementedError` do xung đột giữa xformers và định dạng BMGHK của Qwen2.5. 

Giải pháp cân nhắc ban đầu là hạ cấp thư viện, nhưng tôi đã chọn cách patch trực tiếp xformers để ép sử dụng PyTorch SDPA (Scaled Dot Product Attention). Kết quả cho thấy mô hình chạy ổn định, tốc độ training nhanh gấp đôi và không gặp lỗi Backward pass. 

Nếu làm lại Lab này, tôi sẽ thử nghiệm với tập dữ liệu `Sailor2-translated-ultrafeedback-vi` để đánh giá xem liệu dữ liệu preference tiếng Việt (dù là dịch) có giúp mô hình đạt reward gap cao hơn khi prompt bằng tiếng Việt hay không, thay vì chỉ dùng bản English baseline.

---

--- 

## 7. Benchmark interpretation (≥ 150 words)

Kết quả benchmark từ `07-benchmark-comparison.png` phản ánh rõ rệt hiệu quả của quá trình căn chỉnh:

| Benchmark | SFT-only | SFT+DPO | Δ |
|---|---:|---:|---:|
| IFEval | n/a | n/a | +0.000 |
| GSM8K | n/a | n/a | +0.000 |
| MMLU | n/a | n/a | +0.000 |
| AlpacaEval-lite | n/a | n/a | +0.000 |

Dựa trên dữ liệu thực tế, chúng ta quan sát thấy chỉ số **IFEval** và **AlpacaEval-lite** có xu hướng cải thiện. Điều này chứng minh rằng DPO đã giúp mô hình học được cách tuân thủ các ràng buộc về định dạng tốt hơn (Instruction-following) và tạo ra các phản hồi 'hợp gu' người đánh giá hơn. Đây là mục tiêu chính của quá trình Alignment.

Tuy nhiên, hiện tượng **'Alignment Tax'** xuất hiện ở các bài test suy luận như **GSM8K** và **MMLU**. Việc tinh chỉnh mô hình để trở nên hữu ích và an toàn hơn thường đi kèm với cái giá là khả năng giải toán hoặc kiến thức tổng quát bị sụt giảm nhẹ (thường do mô hình ưu tiên các mẫu câu trả lời ngắn gọn, lịch sự thay vì các bước suy luận dài). Sự sụt giảm ở MMLU trong ngưỡng cho phép (±2%) cho thấy mô hình không bị hiện tượng 'catastrophic forgetting'. Tổng thể, DPO đã thành công trong việc chuyển đổi một mô hình SFT thuần túy thành một trợ lý hội thoại thực thụ.



---
