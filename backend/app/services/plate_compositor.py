"""Shared crop registration and multiband blending for generated plates."""
import cv2
import numpy as np
from .texture import expand

def multiband(base, edited, mask):
    """Blend low-frequency color broadly and high-frequency detail narrowly."""
    support = expand(mask, 6)
    weight = cv2.GaussianBlur(expand(mask, 2).astype(np.float32),(7,7),1.2)
    weight[mask>0] = 1
    # Never use the selected foreground as a color reference.
    ref = base.copy()
    ref[mask>0] = edited[mask>0]
    delta = edited.astype(np.float32)-ref.astype(np.float32)
    layers = []
    for _ in range(4):
        if min(delta.shape[:2])<16:
            break
        low = cv2.pyrDown(delta)
        size = delta.shape[1::-1]
        layers.append(((delta-cv2.pyrUp(low,dstsize=size))*weight[...,None],size))
        delta,weight = low,cv2.pyrDown(weight)
    out = delta*weight[...,None]
    for band,size in reversed(layers):
        out = cv2.pyrUp(out,dstsize=size)+band
    output = np.clip(ref.astype(np.float32)+out,0,255).round().astype(np.uint8)
    output[support==0] = base[support==0]
    return output


def restore(plate, stable, reference, progress, *, generator, label):
    h,w = stable.shape
    x,y,bw,bh = cv2.boundingRect(stable)
    side = min(max(w,h),max(256,3*max(bw,bh)))
    left = min(max(0,x+(bw-side)//2),max(0,w-side))
    top = min(max(0,y+(bh-side)//2),max(0,h-side))
    roi = np.s_[top:top+side,left:left+side]
    crop = reference[roi]
    ch,cw = crop.shape[:2]
    source = cv2.copyMakeBorder(crop,0,side-ch,0,side-cw,cv2.BORDER_REPLICATE)
    mask = cv2.copyMakeBorder(stable[roi],0,side-ch,0,side-cw,cv2.BORDER_CONSTANT)
    if side>1536:
        source = cv2.resize(source,(1536,1536),interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask,(1536,1536),interpolation=cv2.INTER_NEAREST)
    progress(f"{label} · reconstructing masked area")
    generated = generator(source,mask)
    edited = cv2.resize(generated,(side,side),interpolation=cv2.INTER_LANCZOS4)[:ch,:cw]
    # Register minor translation introduced by editing, using only unmasked pixels.
    visible = 1-expand(stable[roi],5)
    if visible.mean()>.25:
        a,b = [cv2.cvtColor(p,cv2.COLOR_BGR2GRAY) for p in (crop,edited)]
        try:
            score,warp = cv2.findTransformECC(a,b,np.eye(2,3,dtype=np.float32),
                cv2.MOTION_TRANSLATION,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,40,1e-4),visible)
            if score>.7 and np.abs(warp[:,2]).max()<side*.03:
                edited = cv2.warpAffine(edited,warp,(cw,ch),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REFLECT)
        except cv2.error:
            pass
    progress("Matching generated detail and blending edges")
    out = plate.copy()
    out[roi] = multiband(plate[roi],edited,stable[roi])
    return out
