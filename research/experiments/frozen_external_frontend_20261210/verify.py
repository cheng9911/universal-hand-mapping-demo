"""Recompute aggregate comparisons from frozen files, including the partial-frame comparator."""
from missing import *
def main(a):
    ff=json.loads((HERE/'freeze.json').read_text());mf=json.loads((HERE/'missing_freeze.json').read_text())
    assert all(sha(Path(k))==v for k,v in ff['hashes'].items())
    assert mf['code_sha']==sha(HERE/'missing.py') and mf['adapter_freeze_sha']==sha(HERE/'freeze.json')
    d,mean=data(a.work);fit=np.load(HERE/'fit_indices.npz');test=np.load(HERE/'test_indices.npz')['ideal']
    assert set(d['subject'][test])=={10,11,24,25,26} and not set(d['subject'][test])&set(d['subject'][np.r_[fit['train'],fit['validation']]])
    assert np.array_equal(test,np.flatnonzero(d['usage']=='test_unseen'))
    tr=np.flatnonzero(d['usage']=='train');ti,bank=observed(d['raw_world'][tr],d['raw_joint_valid'][tr],mean)
    np.testing.assert_array_equal(tr[ti],fit['train'])
    src=d['raw_world'][test];flags=d['raw_joint_valid'][test]
    i,full=observed(src,flags,mean);j,partial=neighbors(src,flags,bank,mean,mf['k'])
    assert len(i)==3220 and len(j)==832 and not set(i)&set(j)
    rejected=sorted(set(range(len(test)))-set(i)-set(j));assert len(rejected)==1
    rid=test[rejected[0]];edge=lengths(d['raw_world'][rid])[11]
    assert d['raw_joint_valid'][rid,[11,12]].all() and edge>.25
    allx=np.concatenate([full,partial]);ids=np.r_[test[i],test[j]]
    models={k:ZeroShotDecoder(p) for k,p in [('frozen_aug',PRIOR/'motion_aug.npz'),('human_adapter',HERE/'motion_observed.npz')]}
    m=json.loads((HERE/'missing_results.json').read_text());r=json.loads((HERE/'results.json').read_text())
    rests,man=targets(a,mean);assert man==ff['targets']
    out={'excluded_id':str(d['ids'][rid]),'excluded_edge_length_mm':edge*1000,'outcomes':{}}
    for h,rest in rests.items():
        ref=pose_from_rot(d['world_rotations'][ids],rest);out['outcomes'][h]={}
        for k,model in models.items():
            pred=model.geometry(allx,rest)
            assert np.isfinite(pred).all() and np.max(np.abs(lengths(pred)-lengths(rest)))<1e-10
            result={n:summary(pred[sl],ref[sl],d['subject'][ids][sl])['rmse'] for n,sl in [('complete',slice(0,len(i))),('partial',slice(len(i),None)),('combined',slice(None))]}
            np.testing.assert_allclose(result['complete'],r['annotation'][h][k]['rmse'],atol=1e-8)
            if k=='human_adapter':
                for n in ['partial','combined']:np.testing.assert_allclose(result[n],m[n][h]['rmse'],atol=1e-8)
            out['outcomes'][h][k]=result
    prior=json.loads((PRIOR/'results.json').read_text())
    np.testing.assert_allclose(prior['shadow']['0']['clean_geometry']['7']['rmse'],r['ideal']['shadow']['frozen_clean']['rmse'],atol=1e-9)
    write(HERE/'verification.json',out)
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['work','xhand','wuji','shadow']:p.add_argument(n,type=Path)
    main(p.parse_args())
