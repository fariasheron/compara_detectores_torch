from ultralytics import YOLO

modelo = YOLO(r'E:\Projetos\compara_detectores_torch\src\model_checkpoints\fold_1\YOLOV8\train\weights\best.pt')
resultados = modelo.predict(
    r'C:\Users\Heron\Pictures\Camera Roll\gatos.jpg',
    save=True, conf=0.01, iou=0.7, max_det=300, agnostic_nms=False
)
r = resultados[0]
print("nº de caixas:", len(r.boxes))
for b in r.boxes:
    print(f"conf={float(b.conf):.3f} xyxy={b.xyxy.tolist()}")