"""Recover moving foreground behind a stationary removal mask."""
import cv2
import numpy as np


def moving_region(img, reference, mask):
    delta = cv2.cvtColor(cv2.absdiff(img, reference), cv2.COLOR_BGR2GRAY)
    moving = ((delta > 24) & (mask == 0)).astype(np.uint8)
    moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    return cv2.morphologyEx(moving, cv2.MORPH_CLOSE, np.ones((13,13),np.uint8))


def recover(bg,i,current):
    """Track visible features in both directions and sample unoccluded pixels."""
    h,w = bg.mask.shape
    moving = moving_region(current,bg.reference,bg.mask)
    if np.count_nonzero(moving & bg.ring)<40:
        return None
    grey = cv2.cvtColor(current,cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(grey,250,.004,4,mask=moving)
    if points is None or len(points)<6:
        return None
    colors = np.zeros_like(current,np.float32)
    weights = np.zeros((h,w),np.float32)
    possible = np.zeros_like(weights)
    for direction in (-1,1):
        initial = points.reshape(-1,2).copy()
        previous = initial.copy()
        last = grey
        for step in range(1,17):
            j = i+step*direction
            if not 0<=j<bg.n:
                break
            source,hidden = bg.sample(j)
            other = cv2.cvtColor(source,cv2.COLOR_BGR2GRAY)
            found,ok,err = cv2.calcOpticalFlowPyrLK(last,other,previous,None,
                                                    winSize=(15,15),maxLevel=3)
            x,y = np.rint(found).astype(int).T
            valid = (ok.ravel()>0)&(err.ravel()<22)&(x>=0)&(x<w)&(y>=0)&(y<h)
            valid &= hidden[y.clip(0,h-1),x.clip(0,w-1)]==0
            valid &= np.linalg.norm(found-previous,axis=1)>.9
            if valid.sum()<5:
                break
            initial,previous,last = initial[valid],found[valid],other
            transform,inliers = cv2.estimateAffinePartial2D(initial,previous,
                method=cv2.RANSAC,ransacReprojThreshold=2.8)
            if transform is None or inliers.sum()<5 or not .65<np.linalg.norm(transform[:,0])<1.45:
                break
            if step<3:
                continue
            # Only sample genuine moving surfaces. The reference is stationary,
            # so it can identify the moving silhouette in the donor view.
            live = moving_region(source,bg.reference,bg.mask|hidden)
            live = cv2.erode(live,np.ones((3,3),np.uint8))
            live[(hidden|bg.mask)>0]=0
            def warp(a):
                return cv2.warpAffine(a,transform,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            coverage = warp(live.astype(np.float32))
            aligned = warp(source)
            # Check the visible car immediately beside the occlusion.
            error = cv2.cvtColor(cv2.absdiff(current,aligned),cv2.COLOR_BGR2GRAY)
            support = (coverage>.99)&(moving>0)
            if support.sum()<60 or np.median(error[support])>25:
                continue
            quality = np.exp(-step/4)*min(1,inliers.sum()/12)
            visible = warp((1-(bg.mask|hidden)).astype(np.float32))>.99
            possible += visible*quality
            confidence = (coverage>.99)*quality
            colors += aligned*confidence[...,None]
            weights += confidence
    if not possible.any():
        return None
    return colors/np.maximum(weights[...,None],1e-6), weights/np.maximum(possible,.003)
