from ultralytics import YOLO
import cv2

# Classe Usada para detectar os objetos
MOSTRAIMAGE = False

# Antes este arquivo usava supervision.tools.detections, que só existe no
# supervision 0.1.0. O RF-DETR exige uma versão nova do supervision, então a
# dependência foi removida: as caixas vêm direto do resultado da Ultralytics.
# A saída é a mesma de antes.


def xyxy_to_xywh(boxes: list) -> list:
    """
    Converte caixas delimitadoras no formato xyxy para xywh.

    :param boxes: Lista de caixas no formato [x_min, y_min, x_max, y_max, classe, conf].
    :return: Lista de caixas no formato [x, y, w, h, classe, conf].
    """
    coco_boxes = []

    for box in boxes:
        x_min, y_min, x_max, y_max, cls, conf = box
        w = x_max - x_min
        h = y_max - y_min
        coco_boxes.append([x_min, y_min, w, h, cls, conf])
    return coco_boxes


_cache = {}


class resultYOLO:

    # Função onde passamos a imagem e o modelo treinado
    def result(frame, modelName, LIMIAR_THRESHOLD):
        if modelName not in _cache:
            _cache.clear()
            model = YOLO(modelName)  # Lendo o modelo Treinado
            model.fuse()
            _cache[modelName] = model
        model = _cache[modelName]

        results = model(frame, verbose=False)  # Ira ler a imagem e marcar os Objetos
        xyxy = results[0].boxes.xyxy.cpu().numpy()
        confidence = results[0].boxes.conf.cpu().numpy()
        class_id = results[0].boxes.cls.cpu().numpy().astype(int)

        if MOSTRAIMAGE:
            cv2.imshow('Quadrados', results[0].plot())
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        yolo_box = []
        for i, bbox in enumerate(xyxy):
            if confidence[i] > LIMIAR_THRESHOLD:
                yolo_box.append([int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]),
                                 int(class_id[i]) + 1, confidence[i]])

        return xyxy_to_xywh(yolo_box)
