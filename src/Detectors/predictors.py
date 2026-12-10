"""Ponto único de predição para todos os modelos.

predict() devolve {'boxes': [[x, y, w, h, category_id, score], ...],
                   'masks': array bool (N, H, W) ou None}

Os imports são feitos só dentro de cada ramo, para que um modelo não exija as
dependências dos outros (ex.: rfdetr, mmdet, vision_transformers).
"""

# Modelos que também devolvem máscaras (entram no results_segm.csv)
SEG_MODELS = ('YOLO26', 'RFDETR', 'MaskRCNN')


def predict(model_name, frame, model_path, fold, threshold):
    if model_name == 'YOLOV8':
        from Detectors.YOLOV8.DetectionsYolov8 import resultYOLO
        return {'boxes': resultYOLO.result(frame, model_path, threshold), 'masks': None}
    if model_name == 'Faster':
        from Detectors.FasterRCNN.inference import ResultFaster
        return {'boxes': ResultFaster.resultFaster(frame, model_path, threshold), 'masks': None}
    if model_name == 'Detr':
        from Detectors.Detr.inference_image_detect import resultDetr
        return {'boxes': resultDetr(fold, frame, threshold), 'masks': None}
    if model_name == 'YOLO26':
        from Detectors.YOLO26.inference import resultYOLO26
        return resultYOLO26(frame, model_path, threshold)
    if model_name == 'RFDETR':
        from Detectors.RFDETR.inference import resultRFDETR
        return resultRFDETR(frame, model_path, threshold)
    if model_name == 'FasterV2':
        from Detectors.TorchvisionV2.inference import resultTorchvisionV2
        return resultTorchvisionV2('faster', frame, model_path, threshold)
    if model_name == 'MaskRCNN':
        from Detectors.TorchvisionV2.inference import resultTorchvisionV2
        return resultTorchvisionV2('mask', frame, model_path, threshold)
    from Detectors.mminference.inference import runMMdetection
    return {'boxes': runMMdetection(model_path, frame, threshold), 'masks': None}
