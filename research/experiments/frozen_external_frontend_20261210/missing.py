"""Additional incomplete-frame diagnostic, separate from the original complete-frame endpoint."""
from study import *
from scipy.spatial.distance import cdist
import hashlib

def neighbors(raw,mask,bank,mean,k):
    """Normalize from observed palm anchors. Retrieve training neighbors using valid sites only."""
    xyzs=[];indices=[]
    for valid in np.unique(mask,axis=0):
        if valid.all() or not valid[0]:continue
        ids=np.flatnonzero((mask==valid).all(1))
        anchors=np.array([j for j in [1,4,7,10] if valid[j]],int)
        if len(anchors)<2:continue
        raw_chunk=raw[ids].copy()
        raw_chunk[:,~valid]=np.nan
        chunk=raw_chunk-raw_chunk[:,:1]
        eligible=np.isfinite(chunk[:,valid]).all((1,2))
        for j in range(1,16):
            if valid[j] and valid[P[j]]:
                l=np.linalg.norm(chunk[:,j]-chunk[:,P[j]],axis=1)
                eligible&=(l>.001)&(l<.25)
        ix=np.flatnonzero(eligible)
        if not len(ix):continue
        A=unit(chunk[ix][:,anchors]);B=unit(mean[anchors]-mean[0])
        u,s,vt=np.linalg.svd(A.transpose(0,2,1)@B)
        u[:,:,-1]*=np.linalg.det(u@vt)[:,None];ok=s[:,1]>1e-6
        aligned=chunk[ix][ok]@(u@vt)[ok];ii=ids[ix][ok]
        for batch in range(0,len(aligned),128):
            v=aligned[batch:batch+128].copy()
            dist=cdist(v[:,valid].reshape(len(v),-1),bank[:,valid].reshape(len(bank),-1),'sqeuclidean')
            nearest=np.argpartition(dist,k-1,axis=1)[:,:k]
            w=1/np.maximum(np.take_along_axis(dist,nearest,axis=1),1e-12);w/=w.sum(1,keepdims=True)
            donor=np.einsum('bk,bkjd->bjd',w,bank[nearest])
            for j in range(1,16):
                if not valid[j]:v[:,j]=v[:,P[j]]+donor[:,j]-donor[:,P[j]]
            okv=(lengths(v)>.001).all(1)&(lengths(v)<.25).all(1)
            xyzs.extend(v[okv]);indices.extend(ii[batch:batch+128][okv])
    order=np.argsort(indices)
    return np.asarray(indices,dtype=int)[order],np.array(xyzs)[order]

def run(a):
    d,mean=data(a.work);f=json.loads((HERE/'freeze.json').read_text())
    assert all(sha(Path(k))==v for k,v in f['hashes'].items())
    model=ZeroShotDecoder(HERE/'motion_observed.npz')
    train=np.flatnonzero(d['usage']=='train')
    tr,bank=observed(d['raw_world'][train],d['raw_joint_valid'][train],mean)
    assert np.array_equal(train[tr],np.load(HERE/'fit_indices.npz')['train'])
    va=np.flatnonzero(d['usage']=='validation')
    if a.stage=='freeze':
        scores={};sets=[]
        for k in [1,8,32]:
            ix,x=neighbors(d['raw_world'][va],d['raw_joint_valid'][va],bank,mean,k)
            sets.append(ix)
            scores[str(k)]=float(np.mean([np.sqrt(np.mean((model.geometry(x,r)-pose_from_rot(d['world_rotations'][va[ix]],r))**2))*1000 for r in synthetic_rests(mean)]))
        assert all(np.array_equal(sets[0],s) for s in sets)
        write(HERE/'missing_freeze.json',dict(test_policy='Incomplete frames only. Observed wrist and >=2 usable palm anchors. 1,8,32 donors; choose on subject 9. No temporal neighbors, invalid coordinates, or test-subject calibration.',n_validation=len(sets[0]),validation_scores=scores,k=int(min(scores,key=scores.get)),adapter_freeze_sha=sha(HERE/'freeze.json'),code_sha=sha(Path(__file__))))
        return
    cfg=json.loads((HERE/'missing_freeze.json').read_text());assert cfg['adapter_freeze_sha']==sha(HERE/'freeze.json') and cfg['code_sha']==sha(Path(__file__))
    test=np.flatnonzero(d['usage']=='test_unseen');raw=d['raw_world'][test];flags=d['raw_joint_valid'][test]
    part_idx,part=neighbors(raw,flags,bank,mean,cfg['k'])
    # Poison all invalid values. Neither selection nor predictions may depend on them.
    corrupt=raw.copy();corrupt[~flags]=1.e6
    ii,xx=neighbors(corrupt,flags,bank,mean,cfg['k'])
    np.testing.assert_array_equal(ii,part_idx);np.testing.assert_allclose(xx,part)
    full_idx,full=observed(raw,flags,mean)
    assert not set(full_idx)&set(part_idx)
    ix=np.r_[full_idx,part_idx];src=np.concatenate([full,part])
    rests,man=targets(a,mean);assert man==f['targets']
    s={'complete':len(full_idx),'incomplete_accepted':len(part_idx),'unscored':len(test)-len(ix),
       'partial_subject_counts':{str(v):int((d['subject'][test[part_idx]]==v).sum()) for v in np.unique(d['subject'][test])},
       'partial':{},'combined':{}}
    for h,r in rests.items():
        ref=pose_from_rot(d['world_rotations'][test[ix]],r);pred=model.geometry(src,r)
        for label,sl in [('combined',slice(None)),('partial',slice(len(full_idx),None))]:
            s[label][h]=summary(pred[sl],ref[sl],d['subject'][test[ix]][sl])
    write(HERE/'missing_results.json',s)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','score'])
    for n in ['work','xhand','wuji','shadow']:p.add_argument(n,type=Path)
    run(p.parse_args())
