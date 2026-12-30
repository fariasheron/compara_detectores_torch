import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

ARCHS = ('faster', 'mask')


def build_model(arch, num_classes, min_size=800, max_size=1333, pretrained=True, score_thresh=0.05):
    """Faster R-CNN v2 ou Mask R-CNN v2 (ResNet50-FPN) com as cabeças trocadas
    para o número de classes do dataset (índice 0 = fundo)."""
    if arch not in ARCHS:
        raise ValueError(f"arch deve ser um de {ARCHS}, recebido: {arch!r}")
    weights = 'DEFAULT' if pretrained else None
    # o torchvision descarta, por padrão, tudo abaixo de 0,05; o limiar precisa ser
    # o mesmo dos outros modelos para o mAP ser comparável
    kw = dict(weights=weights, min_size=min_size, max_size=max_size, box_score_thresh=score_thresh)
    if arch == 'faster':
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(**kw)
    else:
        model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(**kw)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    if arch == 'mask':
        in_ch = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(in_ch, 256, num_classes)
    return model
