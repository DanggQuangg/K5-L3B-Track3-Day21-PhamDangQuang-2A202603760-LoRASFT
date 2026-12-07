# LAB 21 · Báo cáo (1 trang)

Nhóm: [điền tên thành viên] · Máy: [điền: Colab T4 / GPU / Mac / CPU] · Adapter: [điền: live do nhóm train / recorded của GV]
Đường: [điền: LogiX / tự do: dữ liệu của nhóm, benchmark của nhóm, hay cả hai] · Model: [điền: Qwen3-0.6B hoặc model nhóm chọn]
Repo: `K5-L3B-Track3-Day21-PhamDangQuang-2A202603760-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: [điền link HF hoặc Drive] · Công cụ AI đã dùng: Codex (chỉnh mã và kiểm thử)

## 1 · Mask audit
[viết 2–3 câu: phần nào được tính loss, phần nào bị loại, vì sao]

## 2 · Train
<!-- lab21:train:start -->
Config: [điền r, α, target modules, lr, epochs] · rows: [số] · thời gian: [số] phút.
<!-- lab21:train:end -->
[viết cách lọc verdict, khử trùng và kiểm tra dev task IDs không vào train. Nếu dùng adapter recorded, ghi phần thông tin train mà bạn xác minh được.]
[viết 1–2 câu: loss nói gì, và vì sao không dùng nó để kết luận]

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs

<!-- lab21:compare:start -->
| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | [điền mode] | [số] | [số] |
| adapted | zero | [số] | [số] |
| regression: contract còn lại | base → adapted | [số] → [số] | |
<!-- lab21:compare:end -->

Kết luận: [viết: train có thắng prompt mạnh nhất không, trên contract nào, đổi lại cái gì]

## 4 · Export
<!-- lab21:export:start -->
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | [số] |
| GGUF f16 | [số] | [số] |
| GGUF Q8_0 | [số] | [số] |
| GGUF Q4_K_M | [số] | [số] |
<!-- lab21:export:end -->

[viết 1–2 câu: export có làm mất gì không? template có nằm trong GGUF không?]

## 5 · Điều chúng tôi chưa chắc
[viết: giới hạn của phép đo: số task, k, một seed, máy khác nhau …]

## Bonus

<!-- Nếu làm bonus, liên kết các bảng trong results/bonus/ và viết nhận xét bằng lời của bạn.
- So sánh các cấu hình sweep chỉ khác một tham số và ghi xu hướng quan sát được.
- Nêu số tham số hai bên, chênh lệch pass^k và liên hệ với LoRA Without Regret.
- Giải thích lý do đo regression bằng bài số học sau khi train tool + SQL. Ghi kết quả và giới hạn của scorer exact.
- Ghi chênh lệch điểm trên các GGUF và diễn giải ảnh hưởng của template kwargs.
-->
