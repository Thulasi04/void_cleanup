"""Match real nearby texture to the visible border of a persistent occlusion."""
import cv2
import numpy as np


def expand(mask, radius):
    return cv2.dilate(mask, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))


def donor(image, unknown, target):
    # A surrounding band constrains lines, gradients and texture on both sides.
    h,w = unknown.shape
    x,y,bw,bh = cv2.boundingRect(target)
    margin = min(15, max(5, min(bw,bh)//6))
    left,top = max(0,x-margin),max(0,y-margin)
    right,bottom = min(w,x+bw+margin), min(h,y+bh+margin)
    rect = np.s_[top:bottom,left:right]
    band = expand(target[rect], margin) & (1-unknown[rect])
    if not band.any():
        return None
    radius = min(600,max(120,3*max(bw,bh)))
    sx,sy = max(0,left-radius),max(0,top-radius)
    area = np.s_[sy:min(h,bottom+radius),sx:min(w,right+radius)]
    # Reject candidates overlapping any unreconstructed area.
    overlaps = cv2.matchTemplate(unknown[area],target[rect],cv2.TM_CCORR)
    if overlaps.min() > .5:
        return None
    blurred = cv2.GaussianBlur(image[area],(5,5),1.2)
    ref = blurred[top-sy:bottom-sy,left-sx:right-sx]
    score = cv2.matchTemplate(blurred,ref,cv2.TM_SQDIFF,mask=band)
    score /= max(1,3*np.count_nonzero(band))
    # Preserve strong structural edges such as curbs and painted stripes.
    grey = cv2.cvtColor(blurred,cv2.COLOR_BGR2GRAY).astype(np.float32)
    for ax,ay in [(1,0),(0,1)]:
        gradient = cv2.Sobel(grey,cv2.CV_32F,ax,ay,ksize=3)
        gref = gradient[top-sy:bottom-sy,left-sx:right-sx]
        score += cv2.matchTemplate(gradient,gref,cv2.TM_SQDIFF,mask=band)/max(1,np.count_nonzero(band))
    dy,dx = np.ogrid[:score.shape[0],:score.shape[1]]
    score += 25*((dx+sx-left)**2+(dy+sy-top)**2)/radius**2
    # A long line entering the occlusion should continue at the same angle.
    edges = cv2.Canny(blurred,25,60)
    edges[unknown[area]>0] = 0
    lines = cv2.HoughLinesP(edges,1,np.pi/360,40,minLineLength=65,maxLineGap=8)
    separator = None
    if lines is not None:
        best = 0
        for x1,y1,x2,y2 in lines.reshape(-1,4):
            vx,vy = int(x2-x1),int(y2-y1)
            length = np.hypot(vx,vy)
            if length<=best:
                continue
            # Require an endpoint close to the mask and a projected crossing.
            ends = [(x1+sx-left,y1+sy-top),(x2+sx-left,y2+sy-top)]
            if not any(-8<a<right-left+8 and -8<b<bottom-top+8 for a,b in ends):
                continue
            line = np.zeros_like(band)
            a,b = ends[0]
            cv2.line(line,(a-30*vx,b-30*vy),(a+30*vx,b+30*vy),1)
            if np.count_nonzero(line & target[rect]) < 12:
                continue
            best = length
            normal = (-vy/length,vx/length)
            separator = (normal,a,b)
        if best:
            gap = (dx+sx-left)*normal[0]+(dy+sy-top)*normal[1]
            score += 350*np.minimum(gap**2,25)
    score[overlaps > .5] = np.inf
    j,i = np.unravel_index(np.argmin(score),score.shape)
    return rect, np.s_[sy+j:sy+j+bottom-top,sx+i:sx+i+right-left],band,separator


def restore(image, missing, progress):
    unknown = missing.astype(np.uint8)
    if not (1-unknown).any():
        raise ValueError("No background is visible. Supply a clean plate.")
    result = image.copy()
    # Use one contiguous source patch whenever possible. Split large holes
    # from their visible boundary inward if no single patch fits.
    count = 0
    while unknown.any():
        contours,_ = cv2.findContours(unknown,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours,key=cv2.contourArea)
        target = np.zeros_like(unknown)
        cv2.drawContours(target,[contour],-1,1,-1)
        target &= unknown
        match = donor(result,unknown,target)
        if match is None:
            edge = unknown & expand(1-unknown,1)
            ys,xs = np.nonzero(edge)
            cy,cx = ys[len(ys)//2],xs[len(xs)//2]
            for size in (64,32,16,8,4):
                target.fill(0)
                box = np.s_[max(0,cy-size):cy+size,max(0,cx-size):cx+size]
                target[box] = unknown[box]
                match = donor(result,unknown,target)
                if match is not None:
                    break
        if match is None or count>=512:
            raise ValueError("Too little matching background. Supply a clean plate.")
        rect,source,band,separator = match
        patch = result[source].astype(np.float32)
        diff = result[rect].astype(np.float32)-patch
        # Carry smoothly varying illumination across the seam without
        # smoothing the donor's high-frequency grass detail.
        weight = band.astype(np.float32)
        smooth = lambda a: cv2.GaussianBlur(a,(0,0),10)
        correction = smooth(diff*weight[...,None])/(smooth(weight)[...,None]+0.012)
        patch += np.clip(correction,-45,45)
        # Match broad luminance on smooth surfaces. Keep fine grain, and
        # never mix samples from opposite sides of a detected long edge.
        yy,xx = np.indices(band.shape)
        distance = np.full(band.shape,100)
        if separator:
            (nx,ny),a,b = separator
            distance = nx*(xx-a)+ny*(yy-b)
        original = result[rect].astype(np.float32)
        grain = patch - cv2.GaussianBlur(patch,(0,0),2)
        for side in (1,-1):
            zone = distance*side
            known = weight*(zone>11)
            if known.sum()<40:
                continue
            known = known.astype(np.float32)
            def diffuse(arr):
                return cv2.GaussianBlur(arr,(0,0),16)
            div = diffuse(known)
            mean = diffuse(original*known[...,None])/(div[...,None]+1e-7)
            var = diffuse(original**2*known[...,None])/(div[...,None]+1e-7)-mean**2
            deviation = np.sqrt(np.maximum(0,var.mean(axis=2)))
            factor = np.clip((24-deviation)/13,0,1)*np.clip((zone-8)/10,0,1)*np.clip(div*200,0,1)
            patch += (mean+grain-patch)*factor[...,None]
        # Crossfade on the known side only so foreground cannot leak back.
        alpha = cv2.GaussianBlur(expand(target[rect],3).astype(np.float32),(9,9),2)
        alpha[target[rect]>0] = 1
        alpha[(unknown[rect]>0)&(target[rect]==0)] = 0
        blend = result[rect]+(patch-result[rect])*alpha[...,None]
        result[rect] = np.clip(blend,0,255).round().astype(np.uint8)
        unknown[target>0] = 0
        count += 1
        progress(f"Matching nearby texture · patch {count}")
    return result
