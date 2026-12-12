"""Selected original URDF parsing/coupling; no experiment or task logic."""
import xml.etree.ElementTree as ET
import numpy as np
def vec(node, key, default="0 0 0"):
    return np.array([float(x) for x in (node.attrib.get(key, default) if node is not None else default).split()], float)


def parse(path):
    root=ET.parse(path).getroot()
    links=[n.attrib["name"] for n in root.findall("link")]
    joints=[]; by_name={}; children=set()
    for n in root.findall("joint"):
        name=n.attrib["name"]; parent=n.find("parent").attrib["link"]; child=n.find("child").attrib["link"]
        lim=n.find("limit"); axis=n.find("axis")
        a=vec(axis,"xyz","1 0 0"); a=a/np.linalg.norm(a) if np.linalg.norm(a)>0 else np.array([1.,0,0])
        limit={k:float(lim.attrib[k]) for k in ("lower","upper","effort","velocity") if lim is not None and k in lim.attrib}
        m=n.find("mimic")
        d={"name":name,"type":n.attrib.get("type","fixed"),"parent":parent,"child":child,
           "origin_xyz":vec(n.find("origin"),"xyz").tolist(),"origin_rpy":vec(n.find("origin"),"rpy").tolist(),
           "axis":a.tolist(),"limit":limit,"mimic":None if m is None else {"joint":m.attrib["joint"],"multiplier":float(m.attrib.get("multiplier",1)),"offset":float(m.attrib.get("offset",0))}}
        joints.append(d); by_name[name]=d; children.add(child)
    roots=[x for x in links if x not in children]
    return links,joints,by_name,(roots[0] if roots else None)


def coupling(joints, by_name):
    active=[j["name"] for j in joints if j["type"] in ("revolute","continuous","prismatic") and j["mimic"] is None]
    active_idx={n:i for i,n in enumerate(active)}
    visiting=set(); memo={}
    def expr(name):
        if name in memo: return memo[name]
        if name in visiting: raise ValueError(f"mimic cycle at {name}")
        j=by_name[name]
        if j["mimic"] is None:
            if name not in active_idx: return np.zeros(len(active)),0.0
            a=np.zeros(len(active)); a[active_idx[name]]=1; memo[name]=(a,0.); return memo[name]
        visiting.add(name)
        base,off=expr(j["mimic"]["joint"]); visiting.remove(name)
        m=j["mimic"]; out=(base*m["multiplier"], off*m["multiplier"]+m["offset"])
        memo[name]=out; return out
    A=[]; b=[]
    for j in joints:
        a,o=expr(j["name"])
        A.append(a); b.append(o)
    return active, np.asarray(A), np.asarray(b)
