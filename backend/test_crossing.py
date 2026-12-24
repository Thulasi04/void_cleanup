from types import SimpleNamespace

import cv2
import numpy as np

from .app.services.crossing import recover


def test_crossing_restores_visible_vehicle():
    base = np.full((150,320,3),180,np.uint8)
    mask = np.zeros(base.shape[:2],np.uint8)
    mask[15:112,150:170] = 1
    ring = (cv2.dilate(mask,np.ones((15,15),np.uint8))-mask)>0
    car = np.random.default_rng(17).integers(15,115,(55,120,3),dtype=np.uint8)

    def frame(i):
        image = base.copy()
        left = 100+(i-12)*6
        image[50:105,left:left+120]=car
        image[mask>0]=(0,130,0)
        return image,mask

    bg=SimpleNamespace(reference=base,mask=mask,ring=ring,n=25,sample=frame)
    colors, confidence = recover(bg,12,frame(12)[0])
    assert confidence[65:90,152:168].mean()>.9
    assert np.abs(colors[65:90,152:168]-car[15:40,52:68]).mean()<10
    assert recover(bg,12,base) is None
