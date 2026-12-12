"""Inspect raw MediaPipe terminal directions, without a robot model or CAN.

P freezes/saves the same frame with fresh detection; Space resumes/freezes;
R resets tracking; D toggles fresh detection each frame; A starts four-click
manual direction annotation on a frozen image; Q exits.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from .camera import Frame, HandTracker, Webcam

SEGMENTS = {'thumb': (3, 4), 'index': (7, 8), 'middle': (11, 12), 'ring': (15, 16), 'pinky': (19, 20)}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
COLORS = {'thumb': (40, 80, 255), 'index': (40, 230, 255), 'middle': (90, 230, 90),
          'ring': (255, 140, 50), 'pinky': (230, 80, 230)}
ROOT = Path(__file__).resolve().parents[1]


def pixels(normalized, size):
    points = np.asarray(normalized, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError('Expected 21 finite normalized landmarks')
    # X and Y have DIFFERENT normalizing dimensions. Z is not pixel Y/depth.
    return points[:, :2] * np.asarray(size)


def angle_between(a, b):
    a, b = np.asarray(a), np.asarray(b)
    lengths = np.linalg.norm(a) * np.linalg.norm(b)
    return None if lengths < 1e-9 else float(np.degrees(np.arccos(np.clip(a @ b / lengths, -1, 1))))


def analyze(observation, size, finger, previous=None):
    if observation is None:
        return None
    xy = pixels(observation['normalized21'], size)
    world = np.asarray(observation['points21_m'])
    result = {'handedness_score_not_keypoint_accuracy': observation['handedness_score'], 'segments': {}}
    for name, (a, b) in SEGMENTS.items():
        vector, v3 = xy[b]-xy[a], world[b]-world[a]
        row = {'landmark_ids': [a,b], 'image_vector_px': vector.tolist(),
               'image_length_px': float(np.linalg.norm(vector)),
               'image_angle_deg': float(np.degrees(np.arctan2(vector[1], vector[0]))),
               'world_vector_m': v3.tolist(), 'world_length_m': float(np.linalg.norm(v3)),
               'short_image_projection': bool(np.linalg.norm(vector) < 8)}
        if previous is not None:
            old = np.asarray(previous['points21_m'])
            row['world_direction_change_deg'] = angle_between(v3, old[b]-old[a])
        result['segments'][name] = row
    tip = SEGMENTS[finger][1]
    result['thumb_target_image_gap_px'] = float(np.linalg.norm(xy[tip]-xy[4]))
    result['thumb_target_world_gap_m'] = float(np.linalg.norm(world[tip]-world[4]))
    result['interpretation'] = 'Image and world outputs are predictions; no independent physical angle measurement.'
    return result


def compare_manual(observation, clicks, size, finger):
    if observation is None or len(clicks) != 4:
        return None
    xy = pixels(observation['normalized21'], size)
    result = {}
    for k, name in enumerate(('thumb', finger)):
        a, b = SEGMENTS[name]
        start, end = np.asarray(clicks[2*k]), np.asarray(clicks[2*k+1])
        result[name] = {'direction_error_deg_2d': angle_between(xy[b]-xy[a], end-start),
                        'base_error_px': float(np.linalg.norm(xy[a]-start)),
                        'tip_error_px': float(np.linalg.norm(xy[b]-end)),
                        'basis': 'operator_image_annotation_not_3d_ground_truth'}
    return result


def draw_raw(image, observation, finger, fresh=None):
    import cv2
    result = image.copy()
    if observation is not None:
        xy = np.rint(pixels(observation['normalized21'], (image.shape[1], image.shape[0]))).astype(int)
        for a,b in EDGES:
            cv2.line(result, tuple(xy[a]), tuple(xy[b]), (90,170,90), 1, cv2.LINE_AA)
        for i,point in enumerate(xy):
            cv2.circle(result, tuple(point), 3, (230,230,230), -1)
            cv2.putText(result, str(i), tuple(point+[3,-3]), cv2.FONT_HERSHEY_SIMPLEX,.38,(240,240,240),1)
        for name in ('thumb',finger):
            a,b=SEGMENTS[name]
            cv2.arrowedLine(result,tuple(xy[a]),tuple(xy[b]),COLORS[name],3,tipLength=.25)
    if fresh is not None:
        xy = np.rint(pixels(fresh['normalized21'], (image.shape[1], image.shape[0]))).astype(int)
        for name in ('thumb',finger):
            a,b=SEGMENTS[name]
            cv2.arrowedLine(result,tuple(xy[a]),tuple(xy[b]),(255,220,100),2,tipLength=.25)
    return result


def fit_image(image, width, height):
    import cv2
    scale = min(width/image.shape[1],height/image.shape[0])
    w,h = int(round(image.shape[1]*scale)),int(round(image.shape[0]*scale))
    x,y=(width-w)//2,(height-h)//2
    panel=np.full((height,width,3),24,dtype=np.uint8)
    panel[y:y+h,x:x+w]=cv2.resize(image,(w,h))
    return panel,(scale,x,y)


def render(frame, observation, finger, fresh=None, frozen=False, clicks=(), annotation=False):
    import cv2
    annotated=draw_raw(frame.bgr,observation,finger,fresh)
    for k,point in enumerate(clicks):
        cv2.circle(annotated,tuple(np.rint(point).astype(int)),5,(255,0,255),-1)
        cv2.putText(annotated,str(k+1),tuple(np.rint(point).astype(int)+[6,0]),0,.6,(255,0,255),2)
    panel,transform=fit_image(annotated,720,540)
    canvas=np.full((860,1120,3),24,dtype=np.uint8)
    canvas[:540,:720]=panel
    if observation is not None:
        xy=pixels(observation['normalized21'],(frame.bgr.shape[1],frame.bgr.shape[0]))
        ids=[2,3,4,SEGMENTS[finger][0]-1,*SEGMENTS[finger]]
        low=np.floor(xy[ids].min(axis=0)-35).astype(int)
        high=np.ceil(xy[ids].max(axis=0)+35).astype(int)
        x0,y0=np.maximum(low,0);x1,y1=np.minimum(high,[frame.bgr.shape[1],frame.bgr.shape[0]])
        if x1>x0 and y1>y0:
            zoom,_=fit_image(annotated[y0:y1,x0:x1],400,480)
            canvas[30:510,720:]=zoom
        world=np.asarray(observation['points21_m'])-observation['points21_m'][0]
        # Fixed mm scale shared by all axes, no per-axis or per-frame stretching.
        for col,(ax1,ax2,name) in enumerate([(0,1,'World XY'),(0,2,'World XZ'),(1,2,'World YZ')]):
            plot=np.full((270,370,3),24,dtype=np.uint8)
            projected=world[:,[ax1,ax2]]*900+np.array([185,150])
            cv2.putText(plot,name+' (model, metres)',(10,25),0,.48,(210,210,210),1)
            for a,b in EDGES:
                cv2.line(plot,tuple(np.rint(projected[a]).astype(int)),tuple(np.rint(projected[b]).astype(int)),(80,130,80),1)
            for name in ('thumb',finger):
                a,b=SEGMENTS[name]
                cv2.arrowedLine(plot,tuple(np.rint(projected[a]).astype(int)),tuple(np.rint(projected[b]).astype(int)),COLORS[name],2,tipLength=.25)
            canvas[540:810,col*370:col*370+370]=plot
    text='FROZEN' if frozen else 'LIVE RAW'
    cv2.rectangle(canvas,(0,0),(710,29),(15,15,15),-1)
    cv2.putText(canvas,text+' | red=thumb, yellow/colour=target; blue=fresh detection',(8,21),0,.48,(240,240,240),1)
    cv2.putText(canvas,'Raw contact region',(730,23),0,.6,(230,230,230),1)
    cv2.putText(canvas,'P save+fresh detection | Space freeze/resume | R reset | D detection mode | A annotate | Q quit',
                (8,831),0,.48,(240,240,240),1)
    if annotation:
        prompts=['Click thumb IP (3)','Click thumb TIP (4)',f'Click {finger} distal joint ({SEGMENTS[finger][0]})',
                 f'Click {finger} TIP ({SEGMENTS[finger][1]})','Annotation ready: P saves']
        cv2.putText(canvas,prompts[min(len(clicks),4)],(8,807),0,.6,(255,100,255),2)
    return canvas,transform


def save_capture(folder, frame, observation, fresh, finger, mode, clicks, input_mirrored=False):
    import cv2
    folder=Path(folder)/f"direction_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}"
    folder.mkdir(parents=True,exist_ok=False)
    size=(frame.bgr.shape[1],frame.bgr.shape[0])
    def pack(obs):
        if obs is None:
            return None
        return {k: v.tolist() if isinstance(v,np.ndarray) else v for k,v in obs.items()}
    payload={'event':'raw_mediapipe_direction','captured_at_utc':datetime.now(timezone.utc).isoformat(),
             'finger':finger,'mode':mode,'image_size_wh':size,'input_mirrored':input_mirrored,
             'display_mirrored':False,'robot_connected':False,'raw':pack(observation),'fresh':pack(fresh),
             'raw_analysis':analyze(observation,size,finger),'fresh_analysis':analyze(fresh,size,finger),
             'manual_clicks_original_pixels':clicks,'manual_vs_raw':compare_manual(observation,clicks,size,finger),
             'manual_vs_fresh':compare_manual(fresh,clicks,size,finger)}
    for name,image in [('original.png',frame.bgr),('comparison.png',render(frame,observation,finger,fresh,True,clicks)[0])]:
        if not cv2.imwrite(str(folder/name),image):
            raise OSError(f'Failed to save {name}')
    (folder/'landmarks.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    return folder


def main(argv=None):
    import cv2
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=480)
    p.add_argument('--fps',type=int,default=30)
    p.add_argument('--finger',choices=['index','middle','ring','pinky'],default='index')
    p.add_argument('--mode',choices=['tracking','static'],default='tracking')
    p.add_argument('--input-mirrored',action='store_true',help='Only when the camera input itself is mirrored')
    p.add_argument('--output',type=Path,default=ROOT/'work/mediapipe_direction')
    p.add_argument('--max-frames',type=int,default=0)
    a=p.parse_args(argv)
    if min(a.width,a.height,a.fps)<=0 or a.max_frames<0:
        p.error('Positive dimensions/fps and nonnegative frame limit required')
    def tracker(static=False):
        return HandTracker('left',.7,a.input_mirrored,'world',static_image_mode=static,max_num_hands=1)
    camera=active=still=None
    frozen=annotation=False
    frame=observation=fresh=previous=None
    clicks=[]
    transform=(1.,0,0)
    name='Raw MediaPipe - no robot / no smoothing'
    try:
        camera=Webcam(a.camera,a.width,a.height,a.fps)
        active=tracker(a.mode=='static');still=tracker(True)
        cv2.namedWindow(name,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name,1120,860)
        def mouse(event,x,y,_flags,_param):
            if event==cv2.EVENT_LBUTTONDOWN and annotation and frozen and len(clicks)<4 and x<720 and y<540:
                scale,dx,dy=transform
                point=[(x-dx)/scale,(y-dy)/scale]
                if 0<=point[0]<frame.bgr.shape[1] and 0<=point[1]<frame.bgr.shape[0]:
                    clicks.append(point)
        cv2.setMouseCallback(name,mouse)
        print('RAW detector only. No URDF, SDK, contact reference or smoothing. Display is unmirrored.\n'
              'Keep only your LEFT hand in view. P saves original image + raw/fresh landmarks.\n'
              'A freezes for four clicks: thumb IP, thumb tip, target DIP, target tip. P saves annotations.',flush=True)
        count=0;last_log=0.
        while not a.max_frames or count<a.max_frames:
            if not frozen or frame is None:
                frame=camera.read();count+=1
                previous=observation
                observation=active.detect(frame);fresh=None;clicks=[]
                if frame.timestamp-last_log>=1:
                    print(json.dumps({'mode':a.mode,'actual_image_wh':[frame.bgr.shape[1],frame.bgr.shape[0]],
                                      'analysis':analyze(observation,(frame.bgr.shape[1],frame.bgr.shape[0]),a.finger,previous)},allow_nan=False),flush=True)
                    last_log=frame.timestamp
            canvas,transform=render(frame,observation,a.finger,fresh,frozen,clicks,annotation)
            cv2.imshow(name,canvas)
            key=cv2.waitKey(10 if frozen else 1)&0xff
            if key in (27,ord('q')):break
            if key==ord(' '):
                frozen=not frozen;annotation=False
            if key==ord('a'):
                frozen=annotation=True;clicks=[]
            if key==ord('p'):
                frozen=True
                fresh=still.detect(frame)
                folder=save_capture(a.output,frame,observation,fresh,a.finger,a.mode,clicks,a.input_mirrored)
                print(f'Saved {folder}; frozen. Space resumes. Blue arrows = fresh detection.',flush=True)
            if key in (ord('r'),ord('d')):
                if key==ord('d'):a.mode='static' if a.mode=='tracking' else 'tracking'
                active.close();active=tracker(a.mode=='static')
                frozen=annotation=False;observation=None
                print(f'Restarted {a.mode} detector',flush=True)
    finally:
        if camera:camera.close()
        if active:active.close()
        if still:still.close()
        cv2.destroyAllWindows()


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
