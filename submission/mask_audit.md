# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở mode `decision`, loss chỉ được tính trên 37 / 1194 token (3.1%) là quyết định gọi tool cuối cùng (`<tool_call>...</tool_call><|im_end|>`), còn system prompt, lịch sử hội thoại, block `<think></think>` và toàn bộ `<tool_response>` đều bị loại (`labels = -100`). Kết quả từ `<tool_response>` không được tính loss vì đó là dữ liệu phản hồi từ thế giới/SQLite bên ngoài; tính loss lên phần này sẽ dạy model tự bịa observation thay vì chờ kết quả tool thật. Nếu dùng mode `everything`, toàn bộ 1194 / 1194 token (100%) đều mang loss, làm loãng tín hiệu học khỏi quyết định chính và khiến model học thuộc cả phần quan sát. Ngoài ra, khi render cả trajectory một lượt chỉ có 1/4 lượt giữ đúng prefix inference do Qwen3 chỉ chèn `<think>\n\n</think>\n\n` ở lượt cuối, nên cần tách mỗi quyết định thành một dòng train riêng để đảm bảo prompt inference luôn là prefix của text train.
