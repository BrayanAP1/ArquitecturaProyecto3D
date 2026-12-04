import sys,json,collections
from pathlib import Path
sys.path.insert(0,str(Path('.tools').resolve()))
import cv2,rhino3dm as rh
out=Path('mavi-web/dist/assets');out.mkdir(parents=True,exist_ok=True)
cap=cv2.VideoCapture(r'C:\Users\Brayan\OneDrive\Escritorio\explicacionMavi.mp4')
fps=cap.get(cv2.CAP_PROP_FPS); frames=cap.get(cv2.CAP_PROP_FRAME_COUNT)
print('VIDEO',fps,frames,'seconds',frames/fps)
thumbs=[]
for n in range(12):
 cap.set(cv2.CAP_PROP_POS_MSEC,(frames/fps)*1000*(n+.3)/12)
 ok,im=cap.read()
 if ok:
  im=cv2.resize(im,(640,360));cv2.putText(im,str(round((frames/fps)*(n+.3)/12))+' s',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),2);thumbs.append(im)
import numpy as np
cv2.imwrite(str(out/'video-contact.jpg'),np.vstack([np.hstack(thumbs[i:i+3]) for i in range(0,len(thumbs),3)]))
model=rh.File3dm.Read(r'C:\Users\Brayan\OneDrive\Escritorio\MAVI.3dm')
types=collections.Counter(type(o.Geometry).__name__ for o in model.Objects)
layers=[{'index':l.Index,'name':l.Name,'visible':l.Visible,'id':str(l.Id),'parent':str(l.ParentLayerId)} for l in model.Layers]
print(json.dumps({'units':str(model.Settings.ModelUnitSystem),'objects':len(model.Objects),'types':dict(types),'layers':layers},ensure_ascii=False))
(out/'model-info.json').write_text(json.dumps({'layers':layers,'types':dict(types)},ensure_ascii=False),encoding='utf8')

