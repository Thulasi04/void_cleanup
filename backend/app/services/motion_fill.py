"""Use nearby unmasked frames where motion crosses a fixed occlusion."""
import cv2
import numpy as np
from .crossing import recover
from .texture import expand, restore


class Background:
    def __init__(self, frame, n, plate, stable, progress, generator=None):
        self.frame, self.n = frame,n
        x,y,w,h = cv2.boundingRect(stable)
        area = np.s_[max(0,y-150):y+h+150,max(0,x-150):x+w+150]
        self.area = area
        self.mask = stable[area]
        # Pick an actual representative frame, avoiding the ghosts and
        # missing grain left by averaging a moving car into the road.
        ring = (expand(self.mask,20)-self.mask).astype(bool)
        samples = []
        for i in np.unique(np.linspace(0,n-1,min(n,13),dtype=int)):
            img,m = frame(i)
            samples.append((i, img[area][ring], int(m[area][ring].sum())))
        if not ring.any() and generator:
            raise ValueError("Select a smaller area with visible background.")
        if ring.any():
            med = np.median([s[1] for s in samples],axis=0)
            index = min(samples,key=lambda s: np.abs(s[1]-med).sum()+s[2]*765)[0]
            ref,hidden = frame(index)
            ok = (hidden[area]==0)&(self.mask==0)
            plate[area][ok] = ref[area][ok]
        self.reference = plate[area].copy()
        self.plate = generator(plate,stable,ref,progress) if generator else restore(plate,stable,progress)
        self.cache = {}
        self.ring = (expand(self.mask,10)-self.mask).astype(bool)
        self.fade = cv2.GaussianBlur(self.mask.astype(np.float32),(11,11),2)

    def sample(self,i):
        if i not in self.cache:
            image,mask = self.frame(i)
            self.cache[i] = image[self.area].copy(), mask[self.area].copy()
        return self.cache[i]

    def apply(self,i,image):
        current = image[self.area]
        diff = cv2.cvtColor(cv2.absdiff(self.reference,current),cv2.COLOR_BGR2GRAY)
        if np.count_nonzero((diff>28)&self.ring)<24:
            return self.plate
        self.cache = {k:v for k,v in self.cache.items() if abs(k-i)<=16}
        tracked = recover(self,i,current)
        if tracked is not None:
            aligned,confidence = tracked
            patch = self.plate.copy()
            coverage = cv2.GaussianBlur(np.clip((confidence-.22)*2,0,1),(3,3),.65)
            coverage[confidence==0]=0
            patch[self.area] = np.clip(patch[self.area]*(1-coverage[...,None])+aligned*coverage[...,None],0,255)
            patch[self.area] = cv2.blendLinear(patch[self.area],current,self.fade,1-self.fade)
            return patch
        # Match overlapping blocks across time using only the visible border.
        # Motion can vary across a patch, especially at a wheel or shadow edge.
        h,w = diff.shape
        blend = np.zeros_like(current,np.float32)
        weights = np.zeros((h,w),np.float32)
        x,y,bw,bh = cv2.boundingRect(self.mask)
        for top in range(y-12,y+bh,24):
            a,b = max(0,top),min(h,top+48)
            for left in range(x-12,x+bw,40):
                c,d = max(0,left-12),min(w,left+68)
                region = np.s_[a:b,c:d]
                hole = self.mask[region]
                if not hole.any():
                    continue
                band = expand(hole,12)-hole
                if np.count_nonzero((diff[region]>28)&(band>0))<14:
                    continue
                best = np.inf
                donor = None
                grey = cv2.cvtColor(current[region],cv2.COLOR_BGR2GRAY)
                sy,sx = max(0,a-60),max(0,c-110)
                search = np.s_[sy:b+60,sx:d+110]
                for step in (-2,2,-3,3,-5,5):
                    if not 0<=i+step<self.n:
                        continue
                    source,mask = self.sample(i+step)
                    src = cv2.cvtColor(source[search],cv2.COLOR_BGR2GRAY)
                    score = cv2.matchTemplate(src,grey,cv2.TM_SQDIFF,mask=band)
                    invalid = cv2.matchTemplate(mask[search],np.ones_like(hole),cv2.TM_CCORR)
                    score[invalid>.5] = np.inf
                    value,_,(px,py),_ = cv2.minMaxLoc(score)
                    if value<best:
                        best = value
                        donor = source[sy+py:sy+py+b-a,sx+px:sx+px+d-c]
                if donor is None:
                    continue
                weight = cv2.createHanningWindow((d-c,b-a),cv2.CV_32F)
                blend[region] += donor*weight[...,None]
                weights[region] += weight
        patch = self.plate.copy()
        # Interpolate observed changes from both sides of each masked run.
        # Keep the stationary grass in rows where the road alone has changed.
        changed = (diff>26).astype(np.float32)
        changed[self.mask>0]=0
        border = (1-self.mask).astype(np.float32)
        def horizontal(a):
            return cv2.GaussianBlur(a,(0,0),max(12,min(50,bw/3)),sigmaY=3)
        influence = horizontal(changed)/(horizontal(border)+1e-6)
        influence = np.clip((influence-.07)*2.5,0,1)
        # Copy the live exterior, not the reference frame's stale rim.
        exterior = (self.mask==0)&(expand(self.mask,10)>0)
        patch[self.area][exterior] = current[exterior]
        # Blend the entire composite at its perimeter. Fading the donor
        # alone would reveal a fine bright outline of the static plate.
        alpha = np.clip(weights*2,0,1)*influence
        mixed = blend/np.maximum(weights[...,None],1e-5)
        patch[self.area] = np.clip(patch[self.area]*(1-alpha[...,None])+mixed*alpha[...,None],0,255)
        patch[self.area] = cv2.blendLinear(patch[self.area],current,self.fade,1-self.fade)
        return patch
