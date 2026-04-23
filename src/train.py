from ultralytics import YOLO

# Đoạn này để fix lỗi đa luồng trên Windows (bắt buộc phải có)
if __name__ == '__main__':
    
    # 1. Khởi tạo mô hình
    # Tải model YOLOv8 nano (bản nhẹ nhất, chạy nhanh nhất cho máy cá nhân)
    print("--- Đang tải model YOLOv8n... ---")
    model = YOLO("yolov8n.pt") 

    # 2. Bắt đầu huấn luyện (Training)
    # data: Đường dẫn đến file data.yaml (Tính từ thư mục gốc LPR_Project)
    # epochs: Số lần học lặp lại (Để 20 chạy cho nhanh, muốn khôn hơn thì tăng lên 50-100)
    # imgsz: Kích thước ảnh chuẩn hóa (640 là chuẩn của YOLO)
    print("--- Bắt đầu training... Sếp vui lòng đợi nhé! ---")
    model.train(data="dataset/data.yaml", epochs=150, imgsz=640)