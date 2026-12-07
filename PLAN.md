# PLAN · Hoàn thiện LAB 21 (LoRA SFT Qwen3-0.6B)

Repo: `K5-L3A-Track3-Day21-ThanDucTrung-2A202603449-LoRASFT` (đúng mẫu tên cá nhân trong SUBMISSION.md).
Hạn chót: 23h59 ngày lab (GMT+7). Bài tính theo commit cuối trước hạn.

---

## 0 · Quyết định đã chốt

| Câu hỏi | Chọn | Lý do |
|---|---|---|
| Đường đi | **LogiX (mặc định)** | Data, benchmark, checker có sẵn. Đường tự do không được cộng điểm thêm (RUBRIC) mà tốn công làm data card và kiểm overlap. |
| Hình thức | Cá nhân (nhóm 1 người) | TEAM.md chỉ điền dòng 1 |
| Máy chạy bước 2–4 | **Colab T4** | Máy local chỉ có CPU (torch 2.3 bản CPU, chưa có `transformers`). Bước 4 gọi `export.fetch_binaries()`, hàm này chỉ chạy trên Linux và báo lỗi trên Windows. |
| Máy chạy bước 1 + viết tài liệu | Colab (hoặc local nếu muốn) | Bước 1 chỉ cần tokenizer. `verify.py` không cần thư viện nào. |
| Adapter | **live** (tự train) | Hết giờ hoặc mất GPU thì chuyển sang adapter `recorded` của GV (xem §7) |

---

## 1 · Hiện trạng repo: cái gì có sẵn, cái gì phải làm

Code trong `labkit/`, `logix/`, `steps/` **đã chạy được**, không cần viết code mới cho phần bắt buộc.
Việc còn lại là **chạy pipeline, sinh `results/`, rồi viết tài liệu nộp**.

| Deliverable | Trạng thái | Sinh bởi / ai viết |
|---|---|---|
| `submission/mask_audit.md` + nhận xét | ❌ chưa có | `steps/1_mask_audit.py` sinh khung, mình viết 3–5 câu |
| `results/mask_audit.json` | ❌ | bước 1 |
| `adapters/n21-lora/` (không commit, chỉ để link) | ❌ | bước 2 |
| `results/base-tool-zero.json`, `base-tool-few.json`, `base-sql-few.json` | ❌ | bước 3 |
| `results/adapted-tool-zero.json`, `adapted-sql-few.json` | ❌ | bước 3 |
| `results/compare.json`, `results/summary.md` | ❌ | bước 3 |
| `results/export.json`, `results/export-*.json` | ❌ | bước 4 |
| `submission/REPORT.md` | ❌ toàn ô `[điền …]` | mình viết, số lấy từ `results/` |
| `TEAM.md` | ❌ còn template | mình điền |
| `submission/DATA_CARD.md` | không cần (đi LogiX) | để nguyên |
| `results/train_meta.json` (thêm, không bắt buộc) | ❌ | copy từ `adapters/n21-lora/train_meta.json` để có bằng chứng cho REPORT §2 |

Cách `verify.py` chấm (đọc trong code, [verify.py](verify.py)):
- mask_audit.md phải có "Phần được tính loss" + khối code; phần sau `## Nhận xét của bạn` phải có ≥ 2 câu; **không còn dòng `<!-- auto -->`**.
- `compare.json` tồn tại; mọi `base-tool-*.json` và `adapted-tool-zero.json` có **cùng `task_ids`**; base có ≥ 2 mode; có `regression`; mọi `base-*`/`adapted-*` có `label` ∈ {live, recorded}.
- `export.json` có ≥ 2 file và `template_in_gguf = true`.
- REPORT.md không còn `[điền…]`, `[viết…]`, `[số…]`; **phải chứa đúng chuỗi `f"{pass_k:.2f}"`** của base_best và adapted (ví dụ `0.42`).

---

## 2 · Phase 0 · Chuẩn bị (≈ 15′)

- [ ] **Sửa notebook** [notebooks/Lab21_colab.ipynb](notebooks/Lab21_colab.ipynb): ô 0 đang clone repo của GV. Đổi `REPO` thành
      `https://github.com/DucTrung611/K5-L3A-Track3-Day21-ThanDucTrung-2A202603449-LoRASFT.git` để kết quả chạy ngay trong repo của mình.
- [ ] Thêm một ô **lưu kết quả ra Drive** sau mỗi bước (Colab có thể ngắt phiên):
      ```python
      from google.colab import drive; drive.mount('/content/drive')
      !mkdir -p /content/drive/MyDrive/lab21 && cp -r adapters results submission /content/drive/MyDrive/lab21/
      ```
- [ ] Colab: Runtime → T4 GPU → chạy ô 0 (cài `requirements.txt`) và ô 0b (`pytest -q tests`, cần **43 passed**).
- [ ] (Tuỳ chọn, local) `pip install -r requirements.txt` để chạy bước 1 + test trên máy. Lưu ý requirements cần `torch>=2.6`, máy đang có 2.3.

---

## 3 · Phase 1 · CP1 Mask audit (15′, 15 điểm)

Lệnh (**chạy `everything` TRƯỚC, `decision` SAU**):
```bash
python steps/1_mask_audit.py --mode everything | tail -8   # chỉ để xem, so sánh số token
python steps/1_mask_audit.py                                # mode decision: ghi mask_audit.md + mask_audit.json
```
> **Bẫy:** script ghi `results/mask_audit.json` ở **mọi** mode. Chạy `everything` sau cùng thì json sẽ mang `mode: everything`.
> `submission/mask_audit.md` chỉ được ghi ở mode `decision`, và chỉ khi file chưa có hoặc còn dòng `<!-- auto -->`.

Kiểm tra trên output:
- [ ] supervised ≈ 1–5% số token (README nói 3.1% ở row mẫu), chỉ gồm `<tool_call>…</tool_call><|im_end|>`.
- [ ] `tool results supervised? False`, `eval prompt is a prefix … True`.
- [ ] `per mode`: decision < all-assistant < everything.
- [ ] `whole-trajectory render`: 1/4 lượt có prefix đúng. Đây là lý do pipeline cắt **mỗi quyết định một dòng**: template Qwen3 chỉ chèn khối `<think>` rỗng vào lượt assistant cuối.

Viết nhận xét (3–5 câu, **tự viết**, RULES cấm để AI viết thay phần hiểu biết này). Ý cần có:
1. Phần mang loss là gì, bao nhiêu % token.
2. Vì sao tool result bị loại: đó là output của thế giới, train lên nó là dạy model tự bịa observation.
3. Nếu dùng `everything`: loss đổ vào system prompt, schema, tool result, nên model học chép prompt thay vì học quyết định.
4. Vì sao cần kiểm prefix và một dòng cho mỗi quyết định (kết quả position_check 1/4).

- [ ] Xoá dòng `<!-- auto -->` đầu file và comment hướng dẫn.
- [ ] `python verify.py` có hai dòng `PASS 1 · …`.

---

## 4 · Phase 2 · CP2 Data + train (45′, 20 điểm cho §2)

```bash
python steps/2_train.py --smoke     # 32 dòng: kiểm tra pipeline, ra adapters/n21-lora-smoke
python steps/2_train.py             # r=16 α=32 all-linear lr 2e-4 1 epoch → adapters/n21-lora
```
- [ ] Smoke chạy hết, không OOM. Gặp OOM thì thêm `--batch 1` (effective batch vẫn là 8).
- [ ] Bản thật: ghi lại từ output **rows**, **supervised share**, **trainable params**, **số phút**. Data README cho biết sẽ có khoảng 1,040 dòng tool, 130 step.
- [ ] `cp adapters/n21-lora/train_meta.json results/train_meta.json` (bằng chứng config, rows, wall_s, loss_log cho REPORT §2).
- [ ] Kiểm tra `adapters/n21-lora/adapter_config.json` tồn tại.
- [ ] Lưu adapter ra Drive, rồi upload lên HF Hub (private hoặc public) hoặc chia sẻ link Drive để ghi vào REPORT:
      ```python
      from huggingface_hub import HfApi   # HF_TOKEN lấy từ Colab Secrets, KHÔNG in ra output
      api = HfApi()
      api.create_repo("<user>/n21-lora", repo_type="model", exist_ok=True)
      api.upload_folder(folder_path="adapters/n21-lora", repo_id="<user>/n21-lora", repo_type="model")
      ```

Ghi chú cho REPORT §2: pipeline lọc verdict 1,058 → 782 PASS → 727 sau khử trùng (số chính xác lấy từ `pool_report` trong `results/mask_audit.json` / `train_meta.json`), tách theo `task_id` và có `assert_no_leak`. **Không chọn adapter theo loss.**

---

## 5 · Phase 3 · CP3 So sánh (25′, 25 + 15 điểm)

```bash
python steps/3_compare.py --adapter adapters/n21-lora            # đủ 60 dev task / contract, k=3
# máy chậm hoặc sắp hết giờ GPU:
python steps/3_compare.py --adapter adapters/n21-lora --limit 30
cat results/summary.md
```
Plan chạy: base·tool·zero, base·tool·few, base·sql·few → adapted·tool·zero, adapted·sql·few.

- [ ] **Chạy một lệnh duy nhất, đừng đổi `--limit` giữa các lần chạy.** verify đòi mọi run trên cùng `task_ids`.
- [ ] Ghi lại giá trị `--limit` đã dùng (cần cho bước 4).
- [ ] (Tuỳ chọn) `--many` để base có thêm many-shot, tức baseline mạnh hơn và so sánh công bằng hơn. Lệnh chậm hơn, prompt dài hơn.
- [ ] Đọc `compare.json`: `best_base_prompt`, `pass_k`, `tokens_per_solved`, `regression.delta`.
- [ ] Đọc `failures` và `samples` trong `adapted-tool-zero.json` để viết kết luận có lý do (model sai ở bước nào).
- [ ] Lưu `results/` ra Drive.

---

## 6 · Phase 4 · CP4 Export GGUF (20′, 10 điểm)

```bash
python steps/4_export.py --adapter adapters/n21-lora --limit 30
```
> **Bẫy quan trọng:** bước 4 so với `results/adapted-tool-zero.json` và tra `before["per_task"][t]` cho từng task export.
> **`--limit` ở bước 4 phải ≤ `--limit` ở bước 3** (hoặc bước 3 chạy đủ 60). Nếu không sẽ gặp `KeyError`.

- [ ] Output in `chat template stored in GGUF: yes`.
- [ ] `results/export.json` có 4 dòng: HF trước export, f16, Q8_0, Q4_K_M; `same_task_ids: true`.
- [ ] Upload GGUF (khuyến nghị Q4_K_M + f16) lên HF hoặc Drive, lấy link. **Không commit** (đã có `out/` trong `.gitignore`).
- [ ] Lưu `results/` ra Drive.

---

## 7 · Phương án dự phòng

| Sự cố | Làm gì |
|---|---|
| OOM khi train | `--batch 1`; vẫn OOM thì restart runtime |
| OOM khi bước 3 | `--batch 4` (chỉ đổi batch, giữ nguyên `--limit`) |
| Hết giờ GPU / không train kịp | Lấy adapter tham chiếu của GV vào `adapters/`, chạy `3_compare.py --adapter <dir> --label recorded`, ghi rõ trong REPORT ("recorded", phần chấm vẫn live) |
| Colab ngắt phiên | Khôi phục `adapters/` + `results/` từ Drive, chạy tiếp từ bước còn thiếu |
| Bước 4 lỗi tải llama.cpp | Ghi rõ lỗi trong REPORT §4 (RUBRIC: phần không chạy được nhưng nói rõ thì không bị trừ ở tiêu chí đó) |

---

## 8 · Phase 5 · Viết tài liệu nộp (≈ 30′, chạy local)

Đưa `results/` từ Colab về repo: `git push` từ Colab (token trong Colab Secrets), hoặc tải thư mục từ Drive về và copy vào repo.

### `submission/REPORT.md`
Mọi số **copy từ `results/`**, không làm tròn khác đi. AI không được tạo hay sửa số liệu.
- [ ] Header: Nhóm = Thân Đức Trung · Máy = Colab T4 · Adapter = live · Đường = LogiX · Model = Qwen3-0.6B · Repo · link HF/Drive · **Công cụ AI đã dùng** (ghi Claude Code và các công cụ khác nếu có).
- [ ] §1: 2–3 câu tóm mask audit (lấy ý từ Phase 1).
- [ ] §2: config (r=16, α=32, all-linear, lr 2e-4, 1 epoch, effective batch 8, max_length 1536, seed 21), rows, phút (từ `train_meta.json`); 1–2 câu: loss giảm không có nghĩa là model làm đúng task, adapter được đánh giá bằng pass^k trên dev.
- [ ] §3: k = 3, bảng base best (mode) vs adapted (zero): pass^k, tokens/solved; dòng regression sql base → adapted.
      **pass^k ghi dạng 2 chữ số thập phân y như `f"{x:.2f}"`** (verify dò đúng chuỗi này). Kết luận: thắng hay thua prompt mạnh nhất, đổi lại gì (prompt ngắn hơn, ít token / solved hơn, regression SQL ra sao).
- [ ] §4: bảng file / MB / pass^k từ `export.json`. Nói rõ quantize có làm mất điểm không, template có nằm trong GGUF không. Nếu bước 4 chạy `--limit 30`, ghi rõ con số "trước export" chỉ tính trên 30 task đó.
- [ ] §5 giới hạn: số task (60 hoặc limit), k = 3, một seed, temperature 0.7, nhiễu sampling, checker v3 có thể còn lỗ, chỉ một config.

### `TEAM.md`
- [ ] Tên nhóm (cá nhân) · Lớp L3A · Repo; dòng 1 = Thân Đức Trung, MSSV 2A202603449, vai trò: toàn bộ; xoá dòng 2–3.
- [ ] Mục `## ThanDucTrung-2A202603449`: CP1–CP4, 2–3 câu đã làm gì, 100%. Xoá các mục mẫu.

### `submission/mask_audit.md`
- [ ] Nhận xét đã viết ở Phase 1, đã xoá dòng auto.

---

## 9 · Phase 6 · Kiểm tra và nộp

- [ ] `python verify.py` → `0 FAIL`.
- [ ] Đối chiếu bằng mắt: hai số pass^k trong REPORT khớp `results/compare.json`; số export khớp `export.json`.
- [ ] `git status`: đã add `results/*`, `submission/*`, `TEAM.md`, notebook đã sửa. **Không** có `adapters/`, `out/`, `.env`, token.
- [ ] Commit và push trước 23h59. Repo public, hoặc private và mời GV/TA.
- [ ] Kiểm tra link adapter/GGUF mở được ở chế độ ẩn danh.
- [ ] Nộp link repo lên LMS (bài LAB 21).

---

## 10 · Phase 7 · Bonus (tối đa +10, chỉ làm khi phần bắt buộc đã xong và đã push)

> **Bẫy:** mỗi lần chạy `3_compare.py` / `4_export.py` sẽ **ghi đè** `results/compare.json`, `summary.md`, `base-*`, `adapted-*`, `export.json`.
> Trước mỗi thí nghiệm bonus, chép bộ kết quả chính sang chỗ khác, rồi sau mỗi run chép kết quả bonus sang `results/bonus/<tên>/` và **khôi phục bộ chính**.
> (`verify.py` chỉ đọc `results/*.json` ở thư mục gốc, nên thư mục con không ảnh hưởng.) Để tiết kiệm GPU: dùng `--limit 20` cho mọi run bonus và so sánh trong cùng limit đó.

| Thí nghiệm | Điểm | Lệnh | Cần trả lời trong REPORT (mục Bonus) |
|---|---|---|---|
| Micro-sweep r × lr (mỗi lần đổi một thứ) | +5 | `2_train.py --r 4 --out adapters/r4`, `--r 64 --alpha 128 --out adapters/r64`, `--lr 5e-5 --out adapters/lr5e-5`, `--lr 5e-4 --out adapters/lr5e-4`; mỗi adapter chạy `3_compare.py --limit 20` | Bảng pass^k / tokens per solved / regression cho 5 cấu hình (gồm r16-lr2e-4 ở cùng limit). Giữ α/r = 2 khi đổi r, hoặc ghi rõ nếu giữ α cố định |
| `--target q_proj,v_proj` cùng số tham số | +3 | all-linear r=16 có khoảng 22,528·r tham số mỗi layer; q+v có 5,120·r mỗi layer, nên q,v cần **r ≈ 64–70** (`--target q_proj,v_proj --r 64 --alpha 128`). So `trainable params` script in ra với bản all-linear | "LoRA Without Regret": chỉ adapt attention thua all-linear dù cùng số tham số, vì MLP giữ phần lớn tham số. Số đo của mình có khớp không? |
| Train cả hai contract | +5 | `2_train.py --contracts tool sql --out adapters/both` → `3_compare.py --adapter adapters/both --limit 20` | Khi đó SQL đã được train, nên "regression" trên SQL không còn là regression thật. Cần thước đo ngoài: một benchmark không train (`--regress` ở đường tự do), hoặc ghi rõ là không còn contract held-out |
| Export `--no-template-kwargs` | +2 | Chép `results/export*.json` đi trước, rồi `4_export.py --adapter adapters/n21-lora --limit 30 --no-template-kwargs` | Không gửi `enable_thinking=false` thì template trong GGUF bật chế độ thinking: model sinh `<think>…`, tốn token, có thể bị cắt ở `max_tokens`, và lệch với prompt lúc train. So pass^k / token |

---

## 11 · Thứ tự và thời lượng ước tính

| # | Việc | Ở đâu | Ước tính |
|---|---|---|---|
| 0 | Sửa notebook, cài, pytest | Colab | 15′ |
| 1 | CP1 + viết nhận xét | Colab + local | 15′ |
| 2 | CP2 smoke + train thật, upload adapter | Colab T4 | 30–45′ |
| 3 | CP3 compare | Colab T4 | 25–60′ (tuỳ `--limit`) |
| 4 | CP4 export, upload GGUF | Colab T4 | 20–30′ |
| 5 | REPORT, TEAM, mask_audit | local | 30′ |
| 6 | verify, commit, push, nộp LMS | local | 10′ |
| 7 | Bonus (nếu còn thời gian) | Colab | tuỳ |

Thời gian chạy trên GPU là ước tính, ghi số thật từ output vào REPORT.
