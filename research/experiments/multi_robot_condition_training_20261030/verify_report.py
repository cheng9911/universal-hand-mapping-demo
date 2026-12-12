"""Verify six checkpoints and matched results without retraining or test selection."""
from train_compare import *
import csv

def main():
    p=json.loads((OUT/'protocol.json').read_text());d=dict(np.load(ROOT/'work/expansion/data.npz'));c=dict(np.load(OUT/'common.npz'))
    assert sha(ROOT/'work/expansion/data.npz')==p['data_sha256'] and sha(OUT/'common.npz')==p['common_sha256']
    assert sha(ROOT/'work/multi_robot_condition_pilot_20261030/common.npz')==p['prior_common_sha256']
    for f,h in p['source_code_sha256'].items():assert sha(ROOT/f)==h
    va=c['validation_source_indices'];si=c['test_source_indices'];ti=c['test_target_indices'];labels=c['test_groups'];rest=c['target_rest_m']
    assert len(va)==1796 and np.all(d['subject'][va]==9)
    assert len(si)==32424 and np.all(d['usage'][si]=='test_unseen')
    assert (labels=='human').sum()==16212
    for h in ['old_custom']+HANDS:assert (labels==h).sum()==4053
    for t in np.unique(ti[labels=='human']):assert np.all(d['subject'][si[(labels=='human')&(ti==t)]]!=int(c['target_names'][t].rsplit('_',1)[1]))
    reference=pose_from_rot(d['world_rotations'][si],rest[ti]);trainrows=np.flatnonzero(d['usage']=='train')
    verification={};results={};rows=[];maxdelta=0.
    for seed in SEEDS:
        out=OUT/f'seed{seed}';pairs=np.load(out/'pairs.npz');ts=pairs['source_indices'];tt=pairs['target_indices']
        assert sha(out/'pairs.npz')==p['pairs_sha256'][str(seed)]
        assert set(ts)==set(trainrows) and len(ts)==STEPS*BATCH
        subjects,counts=np.unique(d['subject'][ts],return_counts=True);assert len(subjects)==21 and counts.max()-counts.min()<=1
        assert not set(subjects)&set(d['subject'][np.r_[va,si]])
        group=np.r_[d['target_group'],['robot']*3][tt].reshape(STEPS,BATCH)
        for g in ['train','aug_train','custom','robot']:assert np.all((group==g).sum(1)==64)
        assert set(tt[tt>=len(d['target_rest'])])=={list(c['target_names']).index(h) for h in HANDS}
        assert not set(tt)&set(np.flatnonzero(np.isin(d['target_group'],['val','test','aug_test'])))
        for f,h in json.loads((out/'complete.json').read_text())['hashes'].items():assert sha(out/f)==h
        hist=json.loads((out/'history.json').read_text());meta=json.loads((out/'training.json').read_text());r=json.loads((out/'metrics.json').read_text());a=np.load(out/'test_outputs.npz')
        assert len(hist)==30 and hist[-1]['step']==STEPS
        assert np.array_equal(a['source_ids'],d['ids'][si]) and np.array_equal(a['target_indices'],ti)
        assert np.max(abs(a['reference_m']-reference))<1e-12
        for mode in ['length','geometry']:
            assert meta['updates'][mode]==STEPS
            winner=min(hist,key=lambda row:row[mode]['weighted_rmse_mm']);assert meta['best_step'][mode]==winner['step']
            net=restore(out/f'{mode}_best.npz',mode)
            pred=infer(net,d['source'][si],rest[ti],mode);delta=float(np.max(abs(pred-a[mode+'_m'])));assert delta<1e-12;maxdelta=max(maxdelta,delta)
            vmse={}
            for label,t in p['validation_targets'].items():
                target=np.broadcast_to(rest[t],(len(va),16,3));ref=pose_from_rot(d['world_rotations'][va],target)
                vmse[label]=float(np.mean(((infer(net,d['source'][va],target,mode)-ref)*1000)**2))
            score=np.sqrt(.5*vmse['human']+.25*vmse['old_custom']+.25*np.mean([vmse[h] for h in HANDS]))
            assert abs(score-winner[mode]['weighted_rmse_mm'])<1e-9
            for label in r:
                mask=labels==label;x=a[mode+'_m'][mask];assert np.isfinite(x).all()
                value=np.sqrt(np.mean(((x-reference[mask])*1000)**2));assert abs(value-r[label][mode]['coordinate_rmse_mm'])<1e-9
                rows.append({'seed':seed,'target':label,'method':mode,**{k:v for k,v in r[label][mode].items() if not isinstance(v,dict)}})
        verification[str(seed)]={'updates_per_model':STEPS,'train_frames_covered':len(trainrows),'identical_pairs_between_modes':True,
          'all_three_robot_targets_trained':True,'validation_test_subjects_excluded':True,'validation_only_checkpoint_selection':True,
          'test_pairs':len(si),'hashes_match':True,'exact_prediction_replay':True,'balanced_subject_count_range':[int(counts.min()),int(counts.max())]}
        results[seed]=r
    from infer import map_motion
    output=map_motion(d['source'][si[:64]],rest[ti[:64]])
    expected=np.load(OUT/'seed7/test_outputs.npz')['geometry_m'][:64]
    api_delta=float(np.max(abs(output-expected)));assert api_delta<1e-12
    single=map_motion(d['source'][si[0]],rest[ti[0]]);assert np.max(abs(single-expected[0]))<1e-12
    dump(RESULT/'verification.json',{'status':'passed','seeds':verification,'max_replay_difference_m':maxdelta,'inference_api_max_difference_m':api_delta})
    with (RESULT/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    aggregate={}
    for label in results[7]:
        aggregate[label]={}
        for mode in ['length','geometry']:
            values=[results[s][label][mode]['coordinate_rmse_mm'] for s in SEEDS]
            aggregate[label][mode]={'rmse_mm_mean':float(np.mean(values)),'rmse_mm_seed_std_ddof1':float(np.std(values,ddof=1)),'per_seed_rmse_mm':dict(zip(map(str,SEEDS),values))}
        aggregate[label]['geometry_reduction_percent']=100*(1-aggregate[label]['geometry']['rmse_mm_mean']/aggregate[label]['length']['rmse_mm_mean'])
    dump(RESULT/'aggregate.json',aggregate)
    lines=['# 三种子多机器人训练：完整几何主方案与骨长对照','',
      '## 设置','',
      '按用户指定采用完整目标静止骨向量为新主方案；骨长条件为对照。双方都训练原人体形态、原增强形态、旧 Custom，以及 Inspire、Ability、SVH 的 URDF 派生 Custom。不是机器人留出实验，不是原生 MANO 网格扩展。虚拟标记和目标几何沿用已核验版本。','',
      '种子7/17/27，每模型从头训练30,000次更新、batch256、7,680,000次样本呈现。原45维源方向编码不变；目标15维骨长或45维静止骨向量，MLP隐藏层同为128×128，参数30,512/34,352。固定物理量缩放与小实验一致，Adam学习率预先设为余弦1e-3→1e-4。','',
      '每批64真实训练人体目标、64原增强人体目标、64旧Custom、64机器人Custom（三款均匀随机）。全部21个训练主体12,025帧覆盖，主体呈现次数相差不超过1。每个种子的两组共用完全相同配对。','',
      '每1000步在主体9全部1796帧上验证；以人体/旧Custom/三机器人平均MSE的0.5/0.25/0.25权重选模。全部六个模型训练结束后才测试。每款Custom测试全部4053个未见源主体帧；人体测试全部16212个源目标主体不同配对。','',
      '## 结果','',
      '逐坐标RMSE，mm；均值±样本标准差来自三个训练种子，不是帧级置信区间。','',
      '|目标|骨长条件|完整几何条件|几何组相对降低|','|---|---:|---:|---:|']
    for label,a in aggregate.items():
        x=a['length'];y=a['geometry'];lines.append(f"|{label}|{x['rmse_mm_mean']:.3f} ± {x['rmse_mm_seed_std_ddof1']:.3f}|{y['rmse_mm_mean']:.3f} ± {y['rmse_mm_seed_std_ddof1']:.3f}|{a['geometry_reduction_percent']:.1f}%|")
    lines+=['','## 各种子','', '|种子|目标|骨长|几何|','|---|---|---:|---:|']
    for seed in SEEDS:
        for label,r in results[seed].items():lines.append(f"|{seed}|{label}|{r['length']['coordinate_rmse_mm']:.3f}|{r['geometry']['coordinate_rmse_mm']:.3f}|")
    lines+=['','## 验证集模型选择','', '|种子|骨长最佳步|几何最佳步|训练及验证秒数（两组）|','|---|---:|---:|---:|']
    for seed in SEEDS:
        meta=json.loads((OUT/f'seed{seed}/training.json').read_text());lines.append(f"|{seed}|{meta['best_step']['length']}|{meta['best_step']['geometry']}|{meta['total_training_validation_seconds']:.1f}|")
    wins=sum(results[s][t]['geometry']['coordinate_rmse_mm']<results[s][t]['length']['coordinate_rmse_mm'] for s in SEEDS for t in aggregate)
    lines+=['','## 结果解读','',
      f'三种子平均值下，完整几何条件在五组目标上的误差均较低；逐种子逐目标比较为 {wins}/15 项较低。seed7 的 Ability 和 SVH 出现轻微反向差异，不能将平均改善写成每次运行都胜出。',
      '加入同一批机器人Custom并增加训练后，骨长模式同样可以达到亚毫米级教师误差。新几何条件在这个已知目标设置中的额外收益有限，不应把训练覆盖的收益全部归因于表示升级。',
      '人体任务与旧Custom也有平均改善，支持把完整几何条件作为当前继续开发的主方案；仍须独立验证完整机器人链路、时延以及未训练机器人上的泛化。','',
      '![三种子训练曲线与测试比较](training_comparison.png)','',
      '左图为验证误差的三种子均值与范围；右图误差棒为种子间样本标准差，黑点为各个种子。','',
      '## 使用与边界','',
      '- 新主方案入口 `infer.py`，默认使用预先固定的 seed7 geometry_best.npz；没有按测试误差挑选发布种子。另两种子用于重复性评估。',
      '- 输入为相同坐标约定下的规范化16点源骨架和目标静止16点人体骨架，单位米。输出是16点坐标，不是完整MANO旋转或机器人关节角。',
      '- 原权重、旧实验和论文不覆盖。新模型独立保存；旧模式同样加入三款机器人训练，不能与未加入这些目标的历史冻结结果混为一谈。',
      '- 这是未见操作者到已知目标Custom的泛化，不证明未见机器人即插即用。新旧条件在参数量上略有不同，结果是当前配置下的整体对照。',
      '- 保存了固定预算内的最佳验证权重，不自动宣称已完全收敛；最佳步数和完整学习曲线可查。',
      '- 本轮不跑机器人IK、抓握或实时性测试；训练耗时不是推理延迟。',
      '- 逐主体、逐目标、分手指、末节、骨长、P95和最大帧指标见各seed_metrics.json；全部预测、参考、源ID、帧序列、权重和配对在work/multi_robot_condition_training_20261030。','']
    (RESULT/'REPORT.md').write_text('\n'.join(lines))
    dump(RESULT/'primary_model.json',{'mode':'geometry','seed':7,'checkpoint':str(OUT/'seed7/geometry_best.npz'),'sha256':sha(OUT/'seed7/geometry_best.npz'),'selection':'seed7 fixed before test; checkpoint chosen by subject9 validation','interface':'infer.py map_motion(source_m,target_rest_m)','trained_robot_customs':HANDS})
    print('VERIFIED',json.dumps(aggregate,indent=2))

if __name__=='__main__':main()
