import numpy as np
from scipy import ndimage as ndi
d = np.load("data/anneal0_4um.npz"); L = d["labels"]; C=d["conf"]
print("spacing", d["spacing"], "origin", d["origin"])
fp = (L>0)
print("voxels with label on array faces: y=0", fp[:,0].sum(), "y=end", fp[:,-1].sum(), "x=0", fp[:,:,0].sum(), "x=end", fp[:,:,-1].sum())
print("within 2 vox of y_end", fp[:,-3:].sum(), "x_end", fp[:,:,-3:].sum())
# radius profile per angle, averaged over layers, and axial drift of the centre
cs=[]; Rs=[]
for z in range(L.shape[0]):
    m = ndi.binary_fill_holes(L[z]>0); lab,n=ndi.label(m); m = lab==(1+np.argmax(ndi.sum(m,lab,range(1,n+1))))
    yy,xx=np.nonzero(m); cs.append((xx.mean()*4, yy.mean()*4)); Rs.append(np.sqrt(m.sum()/np.pi)*4)
cs=np.array(cs); Rs=np.array(Rs)
print("centre x range %.0f..%.0f um, y range %.0f..%.0f um; area-eq radius %.0f..%.0f um (mean %.0f)"%(cs[:,0].min(),cs[:,0].max(),cs[:,1].min(),cs[:,1].max(),Rs.min(),Rs.max(),Rs.mean()))
print("centre slope x %.2f um/layer, y %.2f um/layer"%tuple(np.polyfit(np.arange(len(cs)),cs,1)[0]))
print("radius by layer block:", [round(Rs[i:i+10].mean()) for i in range(0,70,10)])
# top/bottom layers: label fraction in first/last layer vs middle => is there an end face?
print("footprint area first/mid/last layer (mm2):", [round(fp[z].sum()*16/1e6,3) for z in (0,1,34,68,69)])
