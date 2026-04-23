# --- ĐÂY LÀ HỘP ĐỒ NGHỀ CỦA UTILS.PY ---
import os, time, threading, collections
import urllib.request, json as _json, base64, hashlib, io
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageFilter, ImageEnhance
from dotenv import load_dotenv

load_dotenv() # Khởi tạo môi trường để đọc API (Application Programming Interface - Giao diện lập trình ứng dụng)
# ---------------------------------------

# (Bên dưới là đống code Sếp vừa dán vào: _OR_KEY, OCR, IOUTracker...)

_OR_KEY   = os.getenv("OPENROUTER_API_KEY", "")
_OR_OK    = len(_OR_KEY) > 10
_OR_MODEL = "google/gemini-2.0-flash-lite-001"

if _OR_OK:
    print(f"[PlateVision] OCR: OpenRouter ({_OR_MODEL}) ✓")
else:
    print("[PlateVision] ⚠ Thêm OPENROUTER_API_KEY vào .env")

_easy_reader = None
try:
    import easyocr
    _easy_reader = easyocr.Reader(['en'], gpu=True, verbose=False)
    print("[PlateVision] EasyOCR fallback ✓")
except ImportError:
    pass

_ocr_cache  = {}
_cache_lock = threading.Lock()
_api_times  = collections.deque()
_API_RPM    = 18
_api_lock   = threading.Lock()

def _can_call_api():
    now = time.time()
    with _api_lock:
        while _api_times and now - _api_times[0] > 60:
            _api_times.popleft()
        if len(_api_times) < _API_RPM:
            _api_times.append(now)
            return True
        return False

def _crop_hash(pil_img):
    thumb = pil_img.convert("L").resize((32, 16))
    return hashlib.md5(thumb.tobytes()).hexdigest()

def _prepare_easyocr(pil_img):
    img = np.array(pil_img.convert("RGB"))
    h, w = img.shape[:2]
    if w < 280:
        scale = 280 / w
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_LANCZOS4)
    
    # 1. Chuyển sang ảnh xám
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # 2. Cân bằng sáng (Làm rõ nét các vùng bị tối hoặc quá chói)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
    gray = clahe.apply(gray)
    
    # 3. Làm mờ nhẹ để khử hạt nhiễu
    blur = cv2.GaussianBlur(gray, (3,3), 0)
    
    # ✨ 4. NHỊ PHÂN HÓA ẢNH - BÍ QUYẾT TRỊ BIỂN NGHIÊNG, CHÓI ✨
    # Biến mọi thứ thành trắng/đen tuyệt đối giúp AI đọc chữ cực nhạy
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return thresh

_ALLOWED = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-.")

def _clean(text):
    return "".join(c for c in text.upper() if c in _ALLOWED or c == " ").strip()

def _sharpness_score(pil_img) -> float:
    """
    Đo độ nét của ảnh crop bằng Laplacian variance.
    Số càng cao = ảnh càng nét = biển số đang ở khoảng cách vừa tầm.
    Dùng để chọn frame tốt nhất trong lịch sử track.
    """
    import cv2, numpy as np
    gray = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    # Upscale nhỏ nếu quá nhỏ để Laplacian có đủ pixel để đánh giá
    h, w = gray.shape
    if w < 80:
        gray = cv2.resize(gray, (80, int(80*h/w)))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

_OCR_PROMPT = ("This is a cropped vehicle license plate image. "
               "Return ONLY the plate characters, keep dashes/dots. No explanation.")

def _call_openrouter(img_bytes):
    b64     = base64.b64encode(img_bytes).decode()
    payload = _json.dumps({
        "model": _OR_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text",      "text": _OCR_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        ]}],
        "max_tokens": 32,
    }).encode()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=payload,
        headers={"Authorization": f"Bearer {_OR_KEY}",
                 "Content-Type": "application/json",
                 "HTTP-Referer": "https://platevision.app"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        data = _json.loads(resp.read())
    return data["choices"][0]["message"]["content"].strip()

def ocr_plate(pil_img, track_id=-1):
    h = _crop_hash(pil_img)
    with _cache_lock:
        if h in _ocr_cache: return _ocr_cache[h]

    # ✨ CHIẾN THUẬT SIÊU TỐC: ĐỌC OFFLINE TRƯỚC BẰNG EASYOCR ✨
    result = _easyocr_fallback(pil_img)

    # NẾU đọc offline thất bại HOẶC thiếu chữ (< 5 ký tự) -> Mới gọi API mạng
    if result == "[Không đọc được]" or len(result) < 5:
        if _OR_OK and _can_call_api():
            try:
                w, ht = pil_img.size
                if w < 200:
                    scale = 200 / w
                    pil_img = pil_img.resize((int(w*scale), int(ht*scale)), Image.LANCZOS)
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=92)
                raw    = _call_openrouter(buf.getvalue())
                text   = _clean(raw)
                # Lấy kết quả tốt hơn giữa online và offline
                result = text if len(text) >= 2 else result 
                print(f"[API] Đã nhờ mạng hỗ trợ: {result}")
            except Exception as e:
                pass

    with _cache_lock:
        _ocr_cache[h] = result
        if len(_ocr_cache) > 500: del _ocr_cache[next(iter(_ocr_cache))]
    return result

def _easyocr_fallback(pil_img):
    if not _easy_reader:
        return "[Cần OPENROUTER_API_KEY]"
    try:
        gray    = _prepare_easyocr(pil_img)
        results = _easy_reader.readtext(gray, detail=1, paragraph=False,
                                        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-. ")
        if not results:
            return "[Không đọc được]"
        parts = [_clean(txt) for _, txt, conf in
                 sorted(results, key=lambda r: r[0][0][1])
                 if conf > 0.25 and _clean(txt)]
        return " ".join(parts) or "[Không đọc được]"
    except Exception:
        return "[Không đọc được]"

# ═══════════════════════════════════════════════
#  IOU Tracker — velocity prediction + per-frame smooth
# ═══════════════════════════════════════════════
def _iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    aa = max(1, (a[2]-a[0])*(a[3]-a[1]))
    ab = max(1, (b[2]-b[0])*(b[3]-b[1]))
    return inter / (aa + ab - inter)


class Track:
    """
    Theo dõi một biển số với:
    - velocity: tốc độ di chuyển trung bình (pixel/giây)
    - smooth_bbox: được cập nhật mỗi 30ms trên main thread
    """
    _next_id = 1
    COLORS = [
        (0, 229, 255),   # cyan
        (57, 255, 20),   # green neon
        (255, 165, 0),   # orange
        (255, 50, 150),  # pink
        (150, 100, 255), # purple
        (0, 200, 100),   # teal
    ]

    # Số frame tối thiểu trước khi gửi OCR
    MIN_AGE_FOR_OCR = 1   # OCR từ lần detect đầu (ảnh tĩnh chỉ có 1 lần)
    POOL_SIZE       = 5   # giữ top-5 crop sắc nét nhất

    def __init__(self, bbox, text, conf):
        self.id         = Track._next_id
        Track._next_id += 1
        b = [float(x) for x in bbox]
        self.smooth     = b[:]
        self.target     = b[:]
        self.prev_target= b[:]
        self.velocity   = [0.0, 0.0, 0.0, 0.0]
        self.text       = text
        self.conf       = conf
        self.missed     = 0
        self.age        = 1   # tính lần detect đầu tiên là age=1
        self.last_yolo_t= time.time()
        self.color      = self.COLORS[self.id % len(self.COLORS)]

        # Pool ảnh crop tốt nhất: list of (sharpness, pil_img, yolo_conf)
        self.crop_pool  = []
        # Trạng thái OCR: "pending" | "sent" | "done"
        self.ocr_state  = "pending"
        self.best_text  = ""

    def yolo_update(self, bbox, text, conf, pil_crop=None):
        """Được gọi từ YOLO thread khi có detection mới."""
        now = time.time()
        dt  = max(0.05, now - self.last_yolo_t)
        b   = [float(x) for x in bbox]
        for i in range(4):
            self.velocity[i] = (b[i] - self.target[i]) / dt
        self.prev_target  = self.target[:]
        self.target       = b[:]
        self.last_yolo_t  = now
        self.missed       = 0
        self.age         += 1
        if conf > self.conf:
            self.conf = conf

        # Thêm crop vào pool nếu còn chỗ hoặc nét hơn crop tệ nhất
        if pil_crop is not None and self.ocr_state != "done":
            score = _sharpness_score(pil_crop)
            bw = bbox[2] - bbox[0]  # bonus cho biển gần (rộng hơn)
            score += bw * 0.5       # ưu tiên biển to/gần hơn
            if len(self.crop_pool) < self.POOL_SIZE:
                self.crop_pool.append((score, pil_crop, conf))
            else:
                # Thay thế crop tệ nhất nếu crop mới tốt hơn
                worst_i = min(range(len(self.crop_pool)),
                              key=lambda i: self.crop_pool[i][0])
                if score > self.crop_pool[worst_i][0]:
                    self.crop_pool[worst_i] = (score, pil_crop, conf)

    def best_crop(self):
        """Trả về crop sắc nét nhất trong pool."""
        if not self.crop_pool:
            return None, 0.0
        best = max(self.crop_pool, key=lambda x: x[0])
        return best[1], best[2]  # (pil_img, conf)

    def ready_for_ocr(self) -> bool:
        """
        True khi track sẵn sàng OCR. Có 2 trường hợp:
        1. BÌNH THƯỜNG: đủ age >= 2 → chờ có đủ crop để chọn tốt nhất
        2. KHẨN CẤP:   missed >= 1 → xe sắp ra khỏi màn hình, OCR ngay
                        dù chỉ có 1 crop (không để lọt biển)
        """
        if self.ocr_state != "pending" or len(self.crop_pool) == 0:
            return False
        normal  = self.age >= self.MIN_AGE_FOR_OCR
        urgent  = self.missed >= 1   # xe đang mất dấu → OCR ngay
        return normal or urgent

    def step(self, dt=0.03):
        """
        Được gọi mỗi 30ms trên main thread.
        Cơ chế: Dự đoán vị trí hiện tại bằng Vận tốc + Làm mượt (Smoothing)
        """
        import time
        now = time.time()
        # Tính xem đã bao lâu rồi YOLO chưa cập nhật tọa độ mới
        time_since_yolo = now - self.last_yolo_t 
        
        # 1. DỰ ĐOÁN VỊ TRÍ HIỆN TẠI (Dựa vào vận tốc)
        expected_pos = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            # Tọa độ dự kiến = Tọa độ cũ + (Vận tốc * Thời gian trôi qua)
            expected_pos[i] = self.target[i] + self.velocity[i] * time_since_yolo

        # 2. LÀM MƯỢT KHUNG HÌNH CHUYỂN ĐỘNG
        ALPHA = 0.95   # Tăng độ bám (nhạy hơn so với 0.25 cũ của Sếp)
        
        if self.missed == 0:
            # Có YOLO: Bám mượt mà theo vị trí DỰ KIẾN (đang di chuyển), không bám vị trí tĩnh nữa
            for i in range(4):
                self.smooth[i] += (expected_pos[i] - self.smooth[i]) * ALPHA
        else:
            # Mất dấu YOLO (xe bị che): Trôi tiếp theo quán tính nhưng giảm tốc độ dần
            decay = max(0.0, 1.0 - self.missed * 0.1)
            for i in range(4):
                self.smooth[i] += self.velocity[i] * dt * decay

    def opacity(self):
        """0.0 → 1.0, mờ dần khi missed tăng."""
        return max(0.15, 1.0 - self.missed * 0.12)

    def as_draw(self):
        return (int(self.smooth[0]), int(self.smooth[1]),
                int(self.smooth[2]), int(self.smooth[3]),
                self.conf, self.text, self.color, self.id,
                self.opacity(), self.ocr_state)


class IOUTracker:
    MAX_MISSED = 0    # khung biến mất NGAY khi YOLO không thấy nữa
    MIN_IOU    = 0.20

    def __init__(self):
        self.tracks: list[Track] = []

    def yolo_update(self, detections):
        """Gọi từ YOLO thread. detections = [(x1,y1,x2,y2,conf,text),...]"""
        self.yolo_update_with_crops(
            [(d[0],d[1],d[2],d[3],d[4],d[5],None) for d in detections]
        )

    def yolo_update_with_crops(self, detections):
        """
        detections = [(x1,y1,x2,y2,conf,text,pil_crop), ...]
        Cập nhật tracker + tích lũy crop vào pool của từng track.
        """
        matched_det = set()
        matched_trk = set()

        for di, det in enumerate(detections):
            best_iou, best_ti = 0, -1
            for ti, trk in enumerate(self.tracks):
                iou = _iou(det[:4], trk.target)
                if iou > best_iou:
                    best_iou, best_ti = iou, ti
            if best_iou >= self.MIN_IOU:
                pil_crop = det[6] if len(det) > 6 else None
                self.tracks[best_ti].yolo_update(
                    det[:4], det[5], det[4], pil_crop=pil_crop)
                matched_det.add(di); matched_trk.add(best_ti)

        for ti, trk in enumerate(self.tracks):
            if ti not in matched_trk:
                trk.missed += 1

        for di, det in enumerate(detections):
            if di not in matched_det:
                pil_crop = det[6] if len(det) > 6 else None
                new_trk  = Track(det[:4], det[5], det[4])
                if pil_crop:
                    score = _sharpness_score(pil_crop) + (det[2]-det[0]) * 0.5
                    new_trk.crop_pool.append((score, pil_crop, det[4]))
                self.tracks.append(new_trk)

        evicted = [t for t in self.tracks
                   if t.missed > self.MAX_MISSED
                   and t.ocr_state in ("pending", "sent")
                   and len(t.crop_pool) > 0]
        self.tracks = [t for t in self.tracks if t.missed <= self.MAX_MISSED]
        return evicted

    def step(self, dt=0.03):
        """Gọi mỗi 30ms trên main thread → smooth chuyển động."""
        for trk in self.tracks:
            trk.step(dt)
        return [t for t in self.tracks if t.missed <= self.MAX_MISSED]

    def clear(self):
        self.tracks.clear()
        Track._next_id = 1


# ═══════════════════════════════════════════════
#  Draw tracks lên frame (dùng interpolated bbox)
# ═══════════════════════════════════════════════
# ═══════════════════════════════════════════════
#  Draw tracks lên frame (dùng interpolated bbox)
# ═══════════════════════════════════════════════
def draw_tracks(frame: np.ndarray, tracks: list) -> np.ndarray:
    out = frame.copy()
    for trk in tracks:
        x1, y1, x2, y2, conf, text, color, tid, opacity, ocr_state = trk.as_draw()

        # ✨ ĐÁP ỨNG YÊU CẦU CỦA SẾP: LUÔN LÀ KHUNG MÀU CAM ✨
        c       = (0, 140, 255)   # Mã màu cam (hệ BGR)
        c_solid = (0, 140, 255)   # Nền nhãn cũng màu cam
        thickness = 2

        # Vẽ Bounding box (Khung chữ nhật)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, thickness)

        # Vẽ Corner brackets (Góc bo 4 cạnh cho đẹp)
        cs = 14
        for cx, cy, dx, dy in [
            (x1,y1, 1, 1),(x2,y1,-1, 1),
            (x1,y2, 1,-1),(x2,y2,-1,-1)
        ]:
            cv2.line(out, (cx, cy), (cx+dx*cs, cy), c, 2)
            cv2.line(out, (cx, cy), (cx, cy+dy*cs), c, 2)

        # ✨ KIỂM TRA ĐIỀU KIỆN HIỂN THỊ CHỮ TRÊN KHUNG ✨
        if ocr_state == "done" and text and text != "[Không đọc được]":
            # Đã nhận diện được: Hiện thẳng biển số
            label = f"{text}" 
        else:
            # Chưa nhận diện xong: Chỉ hiện thông báo đang quét
            label = f"..."

        # Vẽ phần nhãn thông tin
        fs, th2 = 0.55, 2
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th2)
        lx = x1; ly = max(th + 10, y1)
        
        # Nền màu cam, chữ màu trắng tinh
        cv2.rectangle(out, (lx, ly-th-8), (lx+tw+8, ly), c_solid, -1)
        txt_color = (255, 255, 255) 
        cv2.putText(out, label, (lx+4, ly-4),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, txt_color, th2)
    return out