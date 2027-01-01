"""三视图像素量测：给图和已知总长，量各站位宽高"""
import sys, json
from PIL import Image
import numpy as np

def measure(path, total_mm, stations=10):
    img = Image.open(path).convert("L")
    a = np.array(img) < 128
    rows, cols = np.where(a)
    x0,x1,y0,y1 = cols.min(),cols.max(),rows.min(),rows.max()
    scale = total_mm/(x1-x0)
    out=[]
    for i in range(stations+1):
        cx = int(x0+(x1-x0)*i/stations)
        col = a[:,max(0,cx-2):cx+3].any(axis=1)
        ys=np.where(col)[0]
        h=(ys.max()-ys.min())*scale if len(ys) else 0
        out.append({"x_mm":round(i*total_mm/stations),"height_mm":round(h)})
    return {"scale_mm_per_px":round(scale,3),"bbox_px":[int(x0),int(y0),int(x1),int(y1)],"stations":out}
if __name__=="__main__":
    print(json.dumps(measure(sys.argv[1],float(sys.argv[2])),ensure_ascii=False))
