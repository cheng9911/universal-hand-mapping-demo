"""Selected original URDF geometry; upstream file and hashes in provenance.json."""
import math, xml.etree.ElementTree as ET
import numpy as np
def vec(node,key,default="0 0 0"):
    raw=node.attrib.get(key,default) if node is not None else default
    return np.array([float(x) for x in raw.split()],float)

def rpy_matrix(rpy):
    r,p,y=rpy; cr,sr=math.cos(r),math.sin(r); cp,sp=math.cos(p),math.sin(p); cy,sy=math.cos(y),math.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])

def transform(xyz,rpy):
    T=np.eye(4); T[:3,:3]=rpy_matrix(rpy); T[:3,3]=xyz; return T

def axis_angle(axis,angle):
    a=np.asarray(axis,float); a=a/(np.linalg.norm(a)+1e-12); x,y,z=a; c=math.cos(angle); s=math.sin(angle); C=1-c
    return np.array([[c+x*x*C,x*y*C-z*s,x*z*C+y*s],[y*x*C+z*s,c+y*y*C,y*z*C-x*s],[z*x*C-y*s,z*y*C+x*s,c+z*z*C]])

def parse_urdf(path):
    root=ET.parse(path).getroot(); links=[n.attrib["name"] for n in root.findall("link")]; joints=[]; children=set()
    for n in root.findall("joint"):
        origin=n.find("origin"); axis=n.find("axis"); lim=n.find("limit"); mn=n.find("mimic")
        a=vec(axis,"xyz","1 0 0"); a=a/(np.linalg.norm(a)+1e-12)
        j={"name":n.attrib["name"],"type":n.attrib.get("type","fixed"),"parent":n.find("parent").attrib["link"],"child":n.find("child").attrib["link"],"xyz":vec(origin,"xyz"),"rpy":vec(origin,"rpy"),"axis":a,"limit":{} if lim is None else {k:float(lim.attrib[k]) for k in ("lower","upper") if k in lim.attrib},"mimic":None if mn is None else {"joint":mn.attrib["joint"],"multiplier":float(mn.attrib.get("multiplier",1)),"offset":float(mn.attrib.get("offset",0))}}
        joints.append(j); children.add(j["child"])
    root_link=next(x for x in links if x not in children); return links,joints,root_link

def fk(joints,root_link,q):
    by_parent={}
    for i,j in enumerate(joints): by_parent.setdefault(j["parent"],[]).append((i,j))
    link={root_link:np.eye(4)}; origins={}; queue=[root_link]
    while queue:
        parent=queue.pop(0)
        for i,j in by_parent.get(parent,[]):
            o=link[parent]@transform(j["xyz"],j["rpy"]); origins[j["name"]]=o
            link[j["child"]]=o @ np.block([[axis_angle(j["axis"],q[i]),np.zeros((3,1))],[np.zeros((1,3)),np.ones((1,1))]])
            queue.append(j["child"])
    return {n:T[:3,3] for n,T in origins.items()},link
