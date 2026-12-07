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

Ở row A-0002, quyết định 3/4, chỉ 37/1194 token (3,1%) mang loss: đúng một khối `<tool_call>` gọi `assign_vehicle` cộng `<|im_end|>`, để model học cả việc dừng sau lời gọi. System prompt, luật vận hành, câu của người dùng, hai lượt gọi tool trước đó và mọi `<tool_response>` chỉ là context. Tool result bị loại vì đó là lời của thế giới (database trả về), không phải thứ model phải viết. Nếu train lên nó, model sẽ học tự bịa kết quả tool, ví dụ tự viết danh sách xe thay vì chờ `find_vehicles`. Ở mode `everything`, cả 1194 token đều mang loss, nên phần lớn gradient đi vào việc chép lại system prompt, schema và tool result, quyết định thật chỉ còn khoảng 3% tín hiệu. Khi render cả trajectory, chỉ 1/4 lượt có prompt inference là prefix của text train, vì template Qwen3 chỉ chèn khối `<think>` rỗng vào lượt assistant cuối. Đó là lý do mỗi quyết định được cắt thành một dòng riêng.
