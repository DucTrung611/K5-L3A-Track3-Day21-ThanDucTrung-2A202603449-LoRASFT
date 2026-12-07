# LAB 21 · Báo cáo (1 trang)

Nhóm: Thân Đức Trung (cá nhân) · Máy: Colab T4 (bước 1 chạy thêm trên CPU local để kiểm tra) · Adapter: live (tự train, `adapter_origin: student`)
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3A-Track3-Day21-ThanDucTrung-2A202603449-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link notebook Colab (đã chạy toàn bộ pipeline): https://colab.research.google.com/drive/1zbgHTCGO2VTC8JIsYGFa6dVrp_hgcBAa?usp=sharing
Adapter / GGUF (Google Drive, thư mục `lab21`): https://drive.google.com/drive/folders/1vBTFwl00spH-mKUWPNqsfwhBCbhNkG3S?usp=sharing (adapters/n21-lora, gguf/n21-Q8_0.gguf, gguf/n21-Q4_K_M.gguf)
Công cụ AI đã dùng: Claude Code (đọc code, lập plan, viết notebook Colab, điều khiển Colab qua trình duyệt, soạn nháp báo cáo). Mọi số liệu lấy từ `results/`.

## 1 · Mask audit
Ở row mẫu A-0002 (quyết định 3/4), chỉ 37/1194 token (3,1%) mang loss: một khối `<tool_call>…</tool_call><|im_end|>`. System prompt, câu hỏi, các lượt trước và mọi tool result chỉ là context. Tool result không mang loss vì đó là lời của database, không phải của model; train lên nó là dạy model bịa observation. Render cả trajectory thì chỉ 1/4 lượt có prompt inference là prefix của text train (khối `<think>` rỗng chỉ có ở lượt cuối), nên mỗi quyết định được cắt thành một dòng riêng.

## 2 · Train
Config: r=16, α=32, all-linear (q,k,v,o,gate,up,down), dropout 0.05, lr 2e-4 cosine, warmup 10, 1 epoch, effective batch 8 (2 × accum 4), max_length 1536, seed 21, fp16 trên T4 · rows: 1040 · thời gian: 11.1 phút (665.8 s, 130 step).
Pool N19: 1058 lượt → 782 PASS sau lọc verdict → 727 sau khử trùng → 1040 row (chỉ contract tool, mỗi quyết định một row); 34,400 / 1,118,648 token (3.08%) mang loss; 10,092,544 tham số train (1.67%). Tách theo `task_id`, `assert_no_leak` đảm bảo không task dev nào vào train.
Loss giảm từ 0.6458 (step 5) xuống 0.0041 (step 130). Con số này chỉ nói model chép lại được quyết định trên chính dữ liệu train, có thể là học thuộc. Vì vậy adapter không được chọn theo loss: kết luận chỉ dựa trên pass^k ở §3, đo trên 60 task dev chưa từng thấy.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

60 task dev mỗi contract, cùng task IDs, temperature 0.7, 3 lượt mỗi task (`results/compare.json`, `results/summary.md`).

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few (4 ví dụ) | 0.27 (0.2667) | 13283 |
| adapted | zero | 0.95 | 3432 |
| regression: contract còn lại (SQL, cùng prompt few) | base → adapted | 0.17 → 0.23 (0.1667 → 0.2333, Δ +0.0666) | |

Chi tiết các run (tool): base·zero pass^k 0.07, pass^1 0.11; base·few pass^k 0.27, pass^1 0.30; adapted·zero pass^k 0.95, pass^1 0.98. Prompt mỗi call: base·few 1920 token, adapted·zero 1055 token.

Kết luận: trên contract tool, adapter (prompt zero) thắng prompt mạnh nhất của base (few-shot) rất xa: pass^3 0.27 → 0.95, và tốn ít token hơn khoảng 3.9 lần cho mỗi task giải được (13283 → 3432). Một phần nhờ prompt ngắn hơn (không còn ví dụ), phần chính là ít lượt hỏng hơn. Base·few hỏng chủ yếu vì không làm đủ chuỗi tool: không đổi xe (23 lượt), không huỷ lô (11), từ chối/huỷ mà không gọi `get_shipment` trước (9). Adapted chỉ còn 1 lượt hỏng cho mỗi loại lỗi. Contract SQL không được train không bị hỏng: pass^3 nhích từ 0.17 lên 0.23, và tỉ lệ đúng format tăng từ 0.68 lên 0.84. Chênh +0.07 chỉ là 4/60 task, nằm trong mức nhiễu của k=3, nên chúng tôi kết luận "không thấy regression", không kết luận "SQL tốt lên".

## 4 · Export
merge (W + α/r·BA) → GGUF f16 → Q8_0 / Q4_K_M → `llama-server --jinja` (GPU, `-ngl 99`) → chạy lại 30 task dev đầu, k=3 (`results/export.json`).

| file | MB | pass^k |
|---|---|---|
| trước export (HF, cùng 30 task) | — | 0.9333 |
| n21-f16.gguf | 1198.2 | 0.9667 |
| n21-Q8_0.gguf | 639.4 | 0.9667 |
| n21-Q4_K_M.gguf | 396.7 | 0.9333 |

Export không làm mất điểm: cả ba file giữ pass^3 0.93–0.97 so với 0.93 trước export, format 1.0. Chênh lệch 0.03 là 1 task trên 30, nằm trong nhiễu sampling (backend khác: transformers và llama.cpp). Q4_K_M nhỏ hơn f16 khoảng 3 lần mà không mất điểm trên slice này. Chat template có nằm trong GGUF (`template_in_gguf: true`, 4168 ký tự) và được dùng qua `--jinja`.

## 5 · Điều chúng tôi chưa chắc
- Chỉ 60 task dev mỗi contract, k=3, một seed, một config (r=16): mỗi task chiếm 0.017 pass^k, nên các chênh lệch nhỏ (regression +0.07, export ±0.03) là nhiễu.
- Bước 3 chạy với `--batch 4` (batch 16 mặc định bị CUDA OOM trên T4). Seed sampling phụ thuộc vị trí trong batch, nên con số không tái tạo y hệt nếu đổi batch. Base và adapted vẫn được chấm cùng điều kiện.
- Bước 4 chỉ đo 30 task đầu, và chạy trên backend khác (llama.cpp) so với bước 3 (transformers).
- Split theo `task_id`, nhưng task dev và train dùng chung các mẫu câu và họ task (lookup, reassign, …). Điểm 0.95 đo khả năng làm đúng task mới cùng phân phối, chưa nói gì về câu hỏi hoặc quy tắc khác hẳn.
- Checker v3 vẫn có thể còn lỗ chưa biết. Chúng tôi chưa đọc tay các trajectory PASS của adapted.
- Bước 4 trên Colab: mặc định server chạy CPU (rất chậm), nên phải đặt `N21_GPU_LAYERS=99`. Bản llama.cpp CUDA cần thư viện CUDA 12 trong khi Colab dùng CUDA 13, nên chúng tôi trỏ `LD_LIBRARY_PATH` tới `libcudart.so.12`/`libcublas.so.12` của các gói pip `nvidia-*`. Lần chạy thành công được gọi từ terminal Colab, cùng lệnh `steps/4_export.py --adapter adapters/n21-lora --limit 30`.

## 6 · Bonus: export với `--no-template-kwargs` (+2)
Cùng 3 file GGUF, cùng 30 task, nhưng không gửi `chat_template_kwargs: {enable_thinking: false}` (`results/bonus/no-template-kwargs/export.json`):

| file | pass^k có gửi kwargs | pass^k không gửi |
|---|---|---|
| n21-f16.gguf | 0.9667 | 0.2 |
| n21-Q8_0.gguf | 0.9667 | 0.2333 |
| n21-Q4_K_M.gguf | 0.9333 | 0.2333 |

Không có cờ này, template Qwen3 trong GGUF để model ở chế độ thinking: model mở khối `<think>` dài (trung bình 226 token completion mỗi call so với 92) và bị cắt ở `max_tokens` trước khi kịp trả lời. Lỗi chính là "không có câu trả lời cuối" (46 lượt ở f16), format tụt xuống 0.85–0.89. Adapter được train ở chế độ non-thinking (khối `<think>` rỗng), nên prompt lúc serve phải render đúng như lúc train. Cùng một file weights, chỉ khác một tham số của template, mà pass^3 mất 0.70–0.77. Đây là lý do file đã export phải được đo lại.

## 7 · Bonus: train cả hai contract (+5)
`2_train.py --contracts tool sql --out adapters/both` (r=16, α=32, lr 2e-4, mọi thứ khác giữ nguyên) → 1407 row (1040 tool + 367 sql), 46,029 / 1,224,073 token mang loss (3.76%), 176 step, 14.0 phút. Chấm trên cùng 60 task dev mỗi contract, k=3 (`steps/bonus_eval.py`, `results/bonus/both/`). Base lấy lại từ `results/base-*.json` (cùng task IDs).

| | tool · zero | SQL · few | SQL · zero |
|---|---|---|---|
| base (prompt tốt nhất) | 0.27 (few) | 0.17 | — |
| adapter chỉ tool (r16, §3) | 0.95 · 3432 tok/solved | 0.23 | — |
| adapter cả hai contract | 0.98 · 3416 tok/solved | 0.83 | 0.98 · 295 tok/solved |

Train thêm SQL không làm hỏng tool: pass^3 0.95 → 0.98, tokens per solved gần như không đổi (cùng mức nhiễu 2/60 task). SQL nhảy từ 0.23 lên 0.98 khi hỏi đúng kiểu prompt lúc train (zero). Với prompt few-shot chỉ còn 0.83: 4 ví dụ đặt trước làm prompt lệch khỏi định dạng đã train, đúng bài học "prompt lúc serve phải giống prompt lúc train" ở §6.

Lúc này đo regression bằng gì? Cột "SQL" không còn là regression check nữa, vì SQL đã nằm trong dữ liệu train: điểm cao ở đó là kết quả học, không phải bằng chứng "không quên". Trong LogiX không còn contract nào held-out, nên thứ duy nhất đo được ở đây là **interference** giữa hai contract (tool có tụt khi thêm SQL không: không tụt). Muốn đo regression thật cần một benchmark nằm ngoài dữ liệu train, ví dụ một bộ hỏi đáp tổng quát hoặc một contract thứ ba, đưa vào qua `--regress <benchmark>` ở đường tự do. Chúng tôi chưa chạy benchmark đó, nên không kết luận gì về việc model có quên năng lực chung hay không.

## 8 · Bonus: micro-sweep r × lr
Mỗi lần đổi một thứ so với cấu hình chính (r=16, α=32, lr 2e-4), giữ α/r = 2 khi đổi r. k=3, temperature 0.7.
r=4 được chấm trên đủ 60 task dev. Vì hết giờ, r=64 và hai mức lr chỉ được chấm trên **20 task dev đầu** mỗi contract (`--limit 20`). Để so cùng task, các cột dưới đây tính lại base, r=16 và r=4 trên đúng 20 task đó từ từng trial trong file JSON của chúng.

| cấu hình | tham số train | tool·zero pass^3 (20 task) | tok/solved (20 task) | SQL·few pass^3 (20 task) | tool·zero pass^3 (60 task) |
|---|---|---|---|---|---|
| base (prompt tốt nhất: few) | — | 0.35 | 11072 | 0.20 | 0.27 |
| r=4, α=8 | 2,523,136 (0.42%) | 1.00 | 3052 | 0.20 | 0.87 |
| **r=16, α=32 (chính)** | 10,092,544 (1.67%) | 0.95 | 3104 | 0.20 | 0.95 |
| r=64, α=128 | 40,370,176 (6.34%) | 0.95 | 3038 | 0.30 | — |
| lr 5e-5 (r=16) | 10,092,544 | 1.00 | 3053 | 0.05 (format 0.50) | — |
| lr 5e-4 (r=16) | 10,092,544 | đã train (11.6 phút), chưa chấm xong | — | — | — |

Nhận xét:
- Trên 20 task đầu, mọi cấu hình đều đạt 0.95–1.00. Một task chỉ là 0.05 pass^3, nên slice này **không phân biệt được** các cấu hình. Bằng chứng rõ nhất là r=4: 1.00 trên 20 task đầu nhưng 0.87 trên đủ 60 task, thấp hơn r=16 (0.95). Phần khó nằm ở 40 task sau, nên kết luận về r và lr cần chấm đủ 60 task.
- Rank: r=4 đã đủ để học phần lớn hành vi (gấp 3 lần base trên 60 task) với 1/4 số tham số, nhưng vẫn thua r=16. r=64 có gấp 4 lần tham số nhưng trên slice 20 task không hơn r=16. Tokens per solved gần như không đổi theo r (khoảng 3050), vì số lượt gọi tool do task quyết định.
- Learning rate: lr 5e-5 vẫn đạt 1.00 trên tool, nhưng SQL (contract không train) tụt từ 0.20 xuống 0.05 và format SQL chỉ còn 0.50 (base 0.68, r=16 0.84). Đây là dấu hiệu regression rõ nhất trong toàn bộ sweep, và chỉ thấy được nhờ cột regression. Chúng tôi chưa đọc tay để biết model đang làm gì sai ở SQL, và 20 task là quá ít để khẳng định.
- Hạn chế: runtime Colab bị ngắt lúc 15:58 khi đang chấm lr 5e-4. Kết quả JSON của r=64 và lr 5e-5 nằm trên runtime và bị mất trước khi kịp chép về. Số liệu hai dòng đó chép từ log terminal (`results/bonus/sweep_terminal.png`), không có file JSON từng trial. JSON của r=4 và r=16 có đủ trong `results/bonus/r4/` và `results/`.
