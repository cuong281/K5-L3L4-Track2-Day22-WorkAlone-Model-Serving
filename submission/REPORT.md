# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: cuong281 (làm một mình) · Máy: AMD Ryzen 5 5600H, RAM 15,4 GB, NVIDIA RTX 3050 Laptop 4 GB, Windows 11 · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254), bản CUDA 13.5
Model: Qwen3-1.7B (nhỏ hơn đề vì ổ đĩa và VRAM không đủ cho 8B) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama.cpp b12977 với **Qwen3-1.7B-Q4_K_M**, **`-np 2`**. Cấu hình này có knee **2,006 req/s** (goodput 1,63 req/s, TTFT p95 1,66 s, ITL p50 27 ms) và **qua gate**, nhưng tỉ lệ trùng token đầu chỉ vừa qua ngưỡng (90,3 % so với 90 %).
Kết quả này chỉ nói về tốc độ và độ giống bản 16 bit: cả hai bản quant chỉ đúng 70–73 % bài tiếng Việt, nên chưa đủ cơ sở để cho trợ lý tự quyết việc vận hành.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M.gguf | `results/quant.json` |
| Số slot (-np) | 2 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2,006 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức (`servekit/kv.py`): `bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes mỗi phần tử`.

| Config | layers | kv_heads | head_dim | bytes/token (f16) |
|---|---|---|---|---|
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 |

Đối chiếu với llama-server (Qwen3-1.7B, `-c 4096`, `-np 1`, `-v`):

| Kiểu KV | Tự tính | Server cấp phát | Lệch |
|---|---|---|---|
| f16 (2 byte) | 448 MiB | 448 MiB | 0,00 % |
| q8_0 (34/32 byte) | 238 MiB | 238 MiB | 0,00 % |

Khớp hoàn toàn vì Qwen3 dùng full attention ở mọi layer. Dòng `KV buffer size = 0.00 MiB` đầu tiên trong log là lượt thử "fit", không phải số cấp phát thật. KV q8_0 giảm 47 % bộ nhớ; ảnh hưởng của nó đến chất lượng chưa được đo.

## 2 · Thứ tự prompt

**Dự đoán (ghi trước khi đo):**

1. A có TTFT thấp hơn B, và thường chênh lệch khá rõ. Vì A đặt khối cố định ở đầu nên hệ thống có thể tận dụng prefix caching, không phải xử lý lại toàn bộ phần prompt cố định. B đặt giờ ở đầu làm thay đổi prefix, khiến cache khó được tái sử dụng.
2. Bật `--cache-reuse 256` cho B có thể giúp TTFT nhanh gần bằng A, nếu phần prefix cố định đủ dài và được cache. Cơ chế này cho phép tái sử dụng các KV cache đã tính toán thay vì xử lý lại từ đầu.

Lý do ngắn: đặt nội dung cố định lên đầu giúp tối đa hóa khả năng cache prefix; cache-reuse giúp giảm bất lợi của B nhưng không đảm bảo nhanh bằng A trong mọi trường hợp.

**Kết quả** (Q4_K_M, 20 lượt mỗi biến thể, `-np 1`, trung vị):

| Biến thể | TTFT | prompt_n (tính lại) | cache_n (lấy từ cache) |
|---|---|---|---|
| A · reuse 0 | 44 ms | 42,5 | 2990 |
| B · reuse 0 | 1232 ms | 3018,5 | 14 |
| B · reuse 256 | 1177 ms | 3018,5 | 14 |

- **Dự đoán 1 đúng.** A nhanh hơn B khoảng 28 lần: A chỉ tính lại khoảng 43 token, B tính lại gần cả prompt.
- **Dự đoán 2 sai.** `--cache-reuse 256` không cứu được B: `cache_n` vẫn là 14. Chênh 1232 → 1177 ms không đến từ cache. Theo giải thích trong README (dựa trên `server-context.cpp`, chúng tôi không tự đọc mã nguồn), vòng reuse chỉ bỏ qua được token thừa trong cache, không bỏ qua được token mới của prompt, nên giờ thay đổi ở đầu chặn mọi đoạn khớp phía sau.

Thí nghiệm thêm (`--trim-demo`): khi prompt mới chỉ **bỏ** đoạn ghi chú ở đầu, reuse có tác dụng thật.

| reuse | TTFT khi bỏ ghi chú | prompt_n | cache_n |
|---|---|---|---|
| 0 | 1272 ms | 3000 | 3 |
| 256 | 199 ms | 1 | 3002 |

Kết luận: đặt phần cố định lên đầu; đừng trông vào `--cache-reuse` để sửa một prompt sắp xếp sai.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0,05 · same-top ≥ 90 % · điểm tiếng Việt giảm ≤ 5 điểm. Lý do: dùng ngưỡng ví dụ trong README; với 30 câu, giảm tối đa 5 điểm nghĩa là chỉ được kém bản tham chiếu (Q8_0) 1 câu.

| Bản | GiB | tg128 t/s (5 lần) | pp512 t/s (5 lần) | mean KLD | same-top | PPL(Q)/PPL(base) | Tiếng Việt | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1,03 | 60,0 ± 0,4 | 3058 ± 295 | 0,0201 | 90,3 % | 1,015 | 21/30 | QUA |
| Qwen3-1.7B-Q8_0 | 1,71 | 48,8 ± 0,2 | 3118 ± 486 | 0,0013 | 97,5 % | 1,001 | 22/30 | QUA |

- **Quant tăng tốc decode, không tăng tốc prefill.** Q4_K_M decode nhanh hơn 23 %. Prefill của hai bản chênh nhau ít hơn độ lệch chuẩn.
- **Cái mất:** KLD của Q4_K_M lớn hơn khoảng 16 lần, và đúng ít hơn 1 câu (giảm 3,3 điểm). Một câu trên 30 chưa đủ để nói hai bản khác nhau về chất lượng.
- **Lỗi chung:** phần lớn câu sai của cả hai bản là câu có đáp án "không" nhưng model trả lời "có" (luật COD, quá tải, y tế). Gate hiện tại chỉ so với Q8_0 nên không bắt được lỗi này; muốn ship thật cần thêm ngưỡng điểm tuyệt đối.
- **Cửa 2 (context dài):** chưa đo.

Base logits do chúng tôi tự tính từ Qwen3-1.7B-BF16 (unsloth), `-c 512`, 8 chunk, trên `data/logix/kld_text.txt`.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Tải open-loop Poisson (seed 22), 20 request mỗi mức, prefix chung, 32 token đầu ra (`ignore_eos`), `-c = 4096 × np`, Q4_K_M.

TTFT p95 theo rate (giây; **đậm** = knee, "–" = không đo vì script đã dừng thang):

| rate (req/s) | -np 1 | -np 2 | -np 4 |
|---|---|---|---|
| 0,803 | 1,08 | 0,59 | 0,62 |
| 1,204 | 1,41 | 0,80 | **1,45** |
| 1,605 | **1,91** | 0,97 | 2,90 |
| 2,006 | 3,23 | **1,66** | 4,13 |
| 2,408 | 4,09 | 2,80 | 5,42 |
| 3,210 | 5,81 | 4,40 | – |
| 4,013 | – | 5,49 | – |

| -np | Knee (req/s) | Goodput tại knee | ITL p50 tại knee |
|---|---|---|---|
| 1 | 1,605 | 1,35 | 19 ms |
| 2 | 2,006 | 1,63 | 27 ms |
| 4 | 1,204 | 1,02 | 68 ms |

- Từ 1 lên 2 slot: knee tăng 25 %, đổi lại ITL tăng từ 19 lên 27 ms.
- Từ 2 lên 4 slot: knee **giảm** còn 1,204 req/s, ITL tăng lên 68 ms (vẫn dưới SLO 100 ms). Giả thuyết là 4 slot (KV f16 khoảng 1,75 GiB) làm 4 GB VRAM bị thiếu; log server không xác nhận điều này và chúng tôi chưa kiểm chứng.

![Knee](../results/sweep.svg)

## Giới hạn

- Model là Qwen3-1.7B, không phải 8B của đề; không suy ra được knee hay chất lượng của 8B.
- Mỗi mức tải chỉ 20 request và cả sweep chỉ chạy một lần; p95 là giá trị thứ 19 trong 20, nên knee có thể xê dịch một mức khi chạy lại.
- Các mức rate cách nhau khá xa, knee thật nằm đâu đó giữa mức đạt và mức vỡ SLO.
- Laptop vẫn mở VS Code và app nền; chưa kiểm soát nhiệt độ hay chế độ nguồn.
- Tập KLD nhỏ (8 × 512 token) và chỉ có 30 task tiếng Việt; same-top của Q4_K_M vượt ngưỡng chỉ 0,3 điểm.
- Mọi request trong sweep chung một prefix 3k token; nếu mỗi request có prefix riêng, knee sẽ thấp hơn (chưa đo).
- Thay đổi so với starter: trên Windows, `servekit/server.py` dừng llama-server bằng `terminate()` thay cho `SIGINT`. File kết quả ghi hệ điều hành là "Windows 10" do cách Python nhận diện; máy chạy Windows 11.

### Lệnh để chạy lại

```
python steps/1_kv.py --model models/Qwen3-1.7B-Q4_K_M.gguf --config data/configs/Qwen3-1.7B.json --cache-types f16 q8_0
python steps/2_prompt_order.py --model models/Qwen3-1.7B-Q4_K_M.gguf --trim-demo
llama-perplexity -m models/Qwen3-1.7B-BF16.gguf -f data/logix/kld_text.txt -c 512 --chunks 8 --kl-divergence-base models/Qwen3-1.7B-base.kld
python steps/3_quant.py --models models/Qwen3-1.7B-Q4_K_M.gguf models/Qwen3-1.7B-Q8_0.gguf --kld-base models/Qwen3-1.7B-base.kld
python steps/4_sweep.py --model models/Qwen3-1.7B-Q4_K_M.gguf --slo-ttft 2 --slo-itl 0.1
```
