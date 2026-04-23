import torch

# Lệnh này dùng để hỏi PyTorch xem nó đã nhận được GPU (Graphics Processing Unit - Bộ xử lý đồ họa / Card màn hình) chưa
print("AI đã nhận Card NVIDIA chưa Sếp? Trả lời:", torch.cuda.is_available())