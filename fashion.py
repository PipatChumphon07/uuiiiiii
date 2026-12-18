import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

# โหลดโมเดล
processor = AutoImageProcessor.from_pretrained("valentinafeve/yolos-fashionpedia")
model = AutoModelForObjectDetection.from_pretrained("valentinafeve/yolos-fashionpedia")
model.eval()

# เปิดกล้อง
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("เปิดกล้องไม่ได้ ตรวจสอบสิทธิ์การใช้กล้องหรือเปลี่ยนเลข index เป็น 1")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # แปลงรูปภาพจาก OpenCV (BGR) เป็น RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # เตรียม input สำหรับโมเดล
    inputs = processor(images=rgb_frame, return_tensors="pt")

    # ทำการพยากรณ์ (ไม่ต้องคำนวณ gradient จะเร็วและกินแรมน้อยกว่า)
    with torch.no_grad():
        outputs = model(**inputs)

    # แปลงผลลัพธ์
    results = processor.post_process_object_detection(
        outputs, threshold=0.7, target_sizes=[(frame.shape[0], frame.shape[1])]
    )[0]

    # วาดกรอบรอบวัตถุ
    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        box = box.int().numpy()
        label_name = model.config.id2label[label.item()]
        score_text = f"{label_name}: {score:.2f}"

        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        cv2.putText(
            frame, score_text, (box[0], max(box[1] - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
        )

    # แสดงผล
    cv2.imshow("YOLOS Object Detection", frame)

    # ออกจาก loop หากกด 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ปิดกล้องและหน้าต่าง
cap.release()
cv2.destroyAllWindows()
