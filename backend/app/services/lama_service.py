"""Local LaMa FP32 using the fixed-size Carve ONNX export."""
from functools import lru_cache
import cv2
import numpy as np
from .video_processor import ROOT

WEIGHTS = ROOT / "models/lama/lama_fp32.onnx"


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(WEIGHTS),options,providers=["CPUExecutionProvider"])


def generate(image,mask):
    if not WEIGHTS.is_file():
        raise ValueError("Install LaMa weights with setup.sh.")
    rgb = cv2.cvtColor(cv2.resize(image,(512,512)),cv2.COLOR_BGR2RGB)
    binary = cv2.resize(mask.astype(np.float32),(512,512),interpolation=cv2.INTER_AREA)>0
    inputs = {"image":rgb.transpose(2,0,1)[None].astype(np.float32)/255,
              "mask":binary[None,None].astype(np.float32)}
    result = session().run(None,inputs)[0]
    if result.shape!=(1,3,512,512) or not np.isfinite(result).all():
        raise ValueError("Invalid LaMa result.")
    rgb = result[0].transpose(1,2,0).clip(0,255).astype(np.uint8)
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
