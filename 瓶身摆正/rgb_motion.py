"""RGB-only cues for the clean red-label and green bottles, normalized to 320x240."""
import cv2
import numpy as np
from frame_evidence import frame_step


def _regions(image):
    h,s,v=cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    colored=(s>80)&(v>60)
    masks={}
    for key, hue in [('green',(h>38)&(h<90)), ('red',(h<10)|(h>170))]:
        _, labels, stats, _=cv2.connectedComponentsWithStats((colored & hue).astype('uint8'))
        keep=stats[:,4]>=35
        keep[0]=False
        masks[key]=keep[labels]
    return masks


def _flow(first, frame, mask):
    pts=cv2.goodFeaturesToTrack(first, 100, .015, 4, mask=mask.astype('uint8'))
    if pts is None or len(pts)<4:
        return None
    to,ok,_=cv2.calcOpticalFlowPyrLK(first,frame,pts,None,winSize=(15,15))
    back,valid,_=cv2.calcOpticalFlowPyrLK(frame,first,to,None,winSize=(15,15))
    good=(ok.ravel()>0)&(valid.ravel()>0)&(np.linalg.norm((pts-back)[:,0],axis=1)<1.)
    if good.sum()<4:
        return None
    return (to-pts)[good,0]


def _wait(gray,masks):
    # Track texture as well as silhouette: rolling can leave the center stationary.
    travel=[]
    areas=[int(m.sum()) for m in masks]
    if min(areas)<180:
        return dict(motion='uncertain', reason='insufficient_visible_area')
    clipped=any(m[:2].any() or m[-2:].any() or m[:,:2].any() or m[:,-2:].any() for m in masks)
    support=cv2.dilate(masks[0].astype('uint8'),np.ones((7,7),'uint8'))
    for frame in gray[1:]:
        delta=_flow(gray[0],frame,support)
        if delta is None:
            return dict(motion='uncertain',reason='tracking_lost')
        travel.append(float(np.percentile(np.linalg.norm(delta,axis=1),75)))
    peak=max(travel)
    cue=dict(peak_flow_px=round(peak,2),clipped=bool(clipped))
    if peak>=1.3:
        return dict(cue,motion='moving',reason='visible_motion')
    if clipped or min(areas)<.75*max(areas):
        return dict(cue,motion='uncertain',reason='partial_visibility')
    if peak>.65:
        return dict(cue,motion='uncertain',reason='small_motion')
    return dict(cue,motion='stationary',reason='stable_visible_features')


def _drop(gray,masks,steps):
    # A descent relative to the arm is a warning only, never a grasp verdict.
    best=None
    for i in range(1,len(gray)):
        a,b=masks[i-1:i+1]
        if min(a.sum(),b.sum())<180:
            continue
        arm=(gray[i-1]<100)&(cv2.dilate(a.astype('uint8'),np.ones((31,31),'uint8'))==0)
        delta=_flow(gray[i-1],gray[i],arm)
        if delta is None:
            continue
        down=float(np.mean(np.nonzero(b)[0])-np.mean(np.nonzero(a)[0]))
        relative=down-float(np.median(delta[:,1]))
        if down>=10 and relative>=10 and (best is None or relative>best['relative_down_px']):
            best=dict(relative_down_px=round(relative,2),interval_steps=steps[i-1:i+1])
    if best:
        return dict(drop='suspected',reason='relative_descent',**best)
    if any(m.sum()<180 for m in masks):
        return dict(drop='uncertain',reason='limited_visibility')
    return dict(drop='not_detected',reason='no_clear_descent')


def analyze(folder, samples, skill):
    if skill not in ('wait','open_gripper','lift','adjust_to_target','retract_held'):
        return None
    by_step={frame_step(f):f for f in samples}
    steps=sorted(by_step)
    field='motion' if skill=='wait' else 'drop'
    def unknown(reason):
        return {field:'uncertain','reason':reason,'frames':len(steps)}
    if len(steps)<3:
        return unknown('short_window')
    gray,regions=[],[]
    for step in steps:
        image=cv2.imread(str(folder/by_step[step]['path']))
        if image is None:
            return unknown('missing_frame')
        image=cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA)
        gray.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
        regions.append(_regions(image))
    key=max(('green','red'),key=lambda k:sum(int(r[k].sum()) for r in regions))
    masks=[r[key] for r in regions]
    cue=_wait(gray,masks) if skill=='wait' else _drop(gray,masks,steps)
    return dict(cue,frames=len(steps))
