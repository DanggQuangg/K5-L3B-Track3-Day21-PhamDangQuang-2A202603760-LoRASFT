# LAB 21 · Báo cáo (1 trang)

Nhóm: Phạm Đăng Quang (cá nhân) · Máy: Kaggle Tesla T4 (CUDA fp16) · Adapter: live (tự train)
Đường: LogiX · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-PhamDangQuang-2A202603760-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: *(chưa upload lên Google Drive / Hugging Face — file hiện lưu cục bộ ở `adapters/n21-lora` và `out/n21-{f16,Q8_0,Q4_K_M}.gguf`, cần tải lên Drive/HF và cập nhật URL vào dòng này trước khi nộp LMS)* · Công cụ AI đã dùng: Codex, Antigravity (hỗ trợ chuẩn bị notebook Colab, cấu hình KRun, sửa lỗi multi-GPU DataParallel/Triton trên Kaggle và kiểm thử)

## 1 · Mask audit
Ở mode `decision`, chỉ 37 / 1194 token (3.1%) thuộc quyết định cuối cùng (`<tool_call>...</tool_call><|im_end|>`) được tính loss, còn system prompt, schema tool, hội thoại trước và toàn bộ `<tool_response>` đều bị mask (`-100`). Phải loại `<tool_response>` khỏi loss vì đó là phản hồi của môi trường bên ngoài chứ không phải hành động của model, đồng thời tách mỗi quyết định thành một dòng riêng để prompt lúc inference luôn là prefix của text train (`prompt_alignment_ok = true`).

## 2 · Train
<!-- lab21:train:start -->

r=16, α=32, target=all-linear, lr=0.0002, epochs=1.
1040 dòng train, 13.44 phút.

<!-- lab21:train:end -->
Dữ liệu từ pool N19 được lọc từ 1058 trajectory ban đầu theo `verdict.ok` còn 782, khử trùng theo `(task_id, messages)` còn 727 trajectory, tách mỗi bước quyết định thành 1 dòng thu được 1040 dòng train (3.08% token mang loss) và kiểm tra bằng `assert_no_leak` để đảm bảo không có `task_id` của tập dev lọt vào train.
Training loss giảm từ 0.6443 (step 5) xuống 0.0040 (step 130, `train_loss` trung bình 0.05804), nhưng loss giảm chỉ phản ánh mức độ khớp chuỗi trên tập train chứ chưa chứng minh model giải đúng bài toán trên môi trường SQLite thật; kết quả bước 3 mới trả lời câu hỏi này.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs

<!-- lab21:compare:start -->

k = 3 · 12 task · adapted: live.

| Run | Prompt | pass^k | Tokens / lượt PASS |
|---|---|---|---|
| Base | few | 0.4167 | 9286 |
| Adapted | zero | 0.9167 | 2883 |
| Regression (sql) | Base → adapted | 0.3333 → 0.5833 | — |

<!-- lab21:compare:end -->

Kết luận: Adapter LoRA thắng rõ rệt baseline prompt mạnh nhất của model gốc (`few-shot`) trên contract `tool`, nâng `pass^3` từ `0.4167` lên `0.9167` và giảm hơn 3 lần lượng token tiêu tốn cho mỗi task giải được (`9286 → 2883` token) do không cần nhồi 4 ví dụ vào prompt. Trên contract không train là `sql` (regression check), model không bị quên kiến thức mà còn cải thiện từ `0.3333` lên `0.5833` (`delta = +0.25`, tỉ lệ đúng format từ `0.72` lên `1.00`).

## 4 · Export
<!-- lab21:export:start -->

8 task · k = 3.

| File | MB | pass^k |
|---|---|---|
| adapted (HF, trước export · cùng task) | — | 0.8750 |
| n21-f16.gguf | 1198.2 | 1.0000 |
| n21-Q8_0.gguf | 639.4 | 1.0000 |
| n21-Q4_K_M.gguf | 396.7 | 0.8750 |

<!-- lab21:export:end -->

Trên cùng 8 task dev (`k = 3`), bản GGUF `f16` (1198.2 MB) và `Q8_0` (639.4 MB) đạt `pass^3 = 1.0000` (không mất điểm so với `0.8750` của HF trước export), còn bản nén mạnh `Q4_K_M` (396.7 MB) giữ nguyên `pass^3 = 0.8750` (`pass^1` giảm nhẹ từ `0.9583` xuống `0.9167`). Cả 3 file GGUF đều mang sẵn `chat_template` (`template_in_gguf = true`) và được chấm với `template_kwargs_sent = true`.

## 5 · Điều chúng tôi chưa chắc
Phép đo CP3 được giới hạn ở 12 task dev mỗi contract và CP4 ở 8 task dev (`k = 3`, `temperature = 0.7`, một seed train `seed = 21`) để vừa thời lượng chạy trên Kaggle T4; vì cỡ mẫu dev còn nhỏ nên mức tăng nhẹ từ `0.8750` (HF) lên `1.0000` (`f16`/`Q8_0`) có thể mang yếu tố dao động ngẫu nhiên khi sampling. Hiện chưa chạy kiểm chứng trên toàn bộ tập dev đầy đủ và chưa thực hiện các thí nghiệm bonus ở nhiều cấu hình `r`/`lr` khác nhau.

## Bonus

<!-- Nếu làm bonus, liên kết các bảng trong results/bonus/ và viết nhận xét bằng lời của bạn.
- So sánh các cấu hình sweep chỉ khác một tham số và ghi xu hướng quan sát được.
- Nêu số tham số hai bên, chênh lệch pass^k và liên hệ với LoRA Without Regret.
- Giải thích lý do đo regression bằng bài số học sau khi train tool + SQL. Ghi kết quả và giới hạn của scorer exact.
- Ghi chênh lệch điểm trên các GGUF và diễn giải ảnh hưởng của template kwargs.
-->
