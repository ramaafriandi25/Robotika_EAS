# ROBOT AI - KURSI
# Perilaku: robot mengikuti kursi. Kalau kursi tidak terlihat, robot berhenti.
from ultralytics import YOLO
import serial
import cv2

PORT = "COM30"
MODEL = "yolov8n.pt"
TARGET = "chair"
CONF = 0.60
STOP_AREA = 0.25          # kursi menutupi >25% layar -> sudah dekat, berhenti

ser = serial.Serial(PORT, 115200, timeout=1)
model = YOLO(MODEL)
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

KET = {'0': '(berhenti)', '1': '(maju)', '2': '(belok kiri)',
       '3': '(belok kanan)', '5': '(putar mencari)'}

last = None
def send(cmd):
    global last
    if cmd != last:
        ser.write(cmd.encode())
        print("Kirim:", cmd, KET.get(cmd, ""))
        last = cmd

while True:
    ok, img = cap.read()
    if not ok:
        break
    h, w = img.shape[:2]

    best = None
    for box in model(img, verbose=False)[0].boxes:
        name, conf = model.names[int(box.cls[0])], float(box.conf[0])
        if name != TARGET or conf < CONF:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
        cv2.putText(img, f"{name} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        if best is None or conf > best[0]:
            best = (conf, x1, y1, x2, y2)

    if best is None:
        send('0')                     # tidak ada kursi -> berhenti
    else:
        _, x1, y1, x2, y2 = best
        cx = (x1 + x2) / 2
        area = (x2 - x1) * (y2 - y1) / (w * h)
        if area > STOP_AREA:
            send('0')                 # sudah dekat -> berhenti
        elif cx < w / 3:
            send('2')                 # kursi di kiri -> belok kiri
        elif cx > 2 * w / 3:
            send('3')                 # kursi di kanan -> belok kanan
        else:
            send('1')                 # kursi di tengah -> maju

    cv2.imshow('Robot Kursi', img)
    if cv2.waitKey(1) == ord('q'):
        break

ser.write(b'0')
ser.close()
cap.release()
cv2.destroyAllWindows()
