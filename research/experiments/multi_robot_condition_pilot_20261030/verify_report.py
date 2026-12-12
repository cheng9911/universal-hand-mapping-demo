"""Verify frozen pairing, exclusion, checkpoints and per-sample results."""
from run import *
import csv

def main():
    p=json.loads((OUT/'protocol.json').read_text());d,rest,names=load();c=dict(np.load(OUT/'common.npz'))
    assert sha(ROOT/'work/expansion/data.npz')==p['data_sha256']
    assert sha(OUT/'common.npz')==p['common_sha256']
    for f,h in p['code_sha256'].items():assert sha(ROOT/f)==h
    for hand,h in p['geometry_sha256'].items():assert sha(ROOT/f'work/cross_robot_custom_20261030/{hand}/geometry.npz')==h
    source=c['train_source_indices'];tr=np.flatnonzero(d['usage']=='train');va=c['validation_source_indices']
    assert set(source)==set(tr) and len(source)==1280000 and np.all(d['usage'][source]=='train')
    subject,n=np.unique(d['subject'][source],return_counts=True);assert len(subject)==21 and n.max()-n.min()<=1
    assert len(va)==1796 and np.all(d['subject'][va]==9)
    si=c['test_source_indices'];ti=c['test_target_indices'];labels=c['test_groups']
    assert len(si)==32424 and np.all(d['usage'][si]=='test_unseen')
    for label,count in [('human',16212)]+[(k,4053) for k in ['old_custom']+HANDS]:assert (labels==label).sum()==count
    for t in np.unique(ti[labels=='human']):assert np.all(d['subject'][si[(labels=='human')&(ti==t)]]!=int(names[t].rsplit('_',1)[1]))
    reference=pose_from_rot(d['world_rotations'][si],rest[ti]);sourceobs=d['source'][si]
    results={};verification={};csvrows=[];maxreplay=0.
    for setting in SETTINGS:
        out=OUT/setting;cfg=p['settings'][setting];pairs=np.load(out/'pairs.npz')['target_indices']
        assert sha(out/'pairs.npz')==cfg['pairs_sha256']
        group=np.r_[d['target_group'],['robot']*3];g=group[pairs].reshape(STEPS,BATCH)
        for k in ['train','aug_train','custom','robot']:assert np.all((g==k).sum(1)==64)
        assert set(pairs[pairs>=len(d['target_rest'])])=={names.index(h) for h in cfg['training_robots']}
        assert not set(pairs)&set(np.flatnonzero(np.isin(d['target_group'],['test','aug_test','val'])))
        if setting!='all':
            held=setting[6:];assert names.index(held) not in pairs and held not in cfg['validation_targets']
        complete=json.loads((out/'complete.json').read_text())
        for f,h in complete['hashes'].items():assert sha(out/f)==h
        a=np.load(out/'test_outputs.npz');r=json.loads((out/'metrics.json').read_text());history=json.loads((out/'history.json').read_text());training=json.loads((out/'training.json').read_text())
        assert np.array_equal(a['source_ids'],d['ids'][si]) and np.array_equal(a['target_indices'],ti)
        assert np.max(abs(a['reference_m']-reference))<1e-12
        for m in ['length','geometry']:
            assert training['updates'][m]==5000
            winner=min(history,key=lambda row:row[m]['weighted_rmse_mm']);assert training['best_step'][m]==winner['step']
            net=restore(out/f'{m}_best.npz',m)
            delta=float(np.max(abs(infer(net,sourceobs,rest[ti],m)-a[m+'_m'])));assert delta<1e-12;maxreplay=max(maxreplay,delta)
            vmse={}
            for label,t in cfg['validation_targets'].items():
                target=np.broadcast_to(rest[t],(len(va),16,3));ref=pose_from_rot(d['world_rotations'][va],target)
                vmse[label]=float(np.mean(((infer(net,d['source'][va],target,m)-ref)*1000)**2))
            score=np.sqrt(.5*vmse['human']+.25*vmse['old_custom']+.25*np.mean([vmse[h] for h in cfg['training_robots']]))
            assert abs(score-winner[m]['weighted_rmse_mm'])<1e-9
        for label,by_method in r.items():
            mask=labels==label
            for method,values in by_method.items():
                x=a[method+'_m'];assert np.isfinite(x).all()
                measured=float(np.sqrt(np.mean(((x[mask]-reference[mask])*1000)**2)))
                assert abs(measured-values['coordinate_rmse_mm'])<1e-9
                csvrows.append({'setting':setting,'target':label,'method':method,**{k:v for k,v in values.items() if not isinstance(v,dict)}})
        for method,usepalm in [('direction_control',False),('palm_geometry_control',True)]:
            assert np.max(abs(direct(sourceobs,rest[ti],usepalm)-a[method+'_m']))<1e-12
        results[setting]=r
        verification[setting]={'all_pairs_and_hashes_valid':True,'all_frames_covered':True,'same_pairs_for_both_models':True,
          'validation_only_selection':True,'held_robot_not_trained_or_selected':True,'prediction_replay_passed':True,
          'test_pairs':len(si),'train_subject_presentation_counts':dict(zip(map(str,subject),map(int,n)))}
    dump(RESULT/'verification.json',{'status':'passed','settings':verification,'max_replay_difference_m':maxreplay,'single_seed':True,'no_ik_or_realtime_test':True})
    with (RESULT/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
    def rm(s,t,m):return results[s][t][m]['coordinate_rmse_mm']
    def change(s,t):return 100*(1-rm(s,t,'geometry')/rm(s,t,'length'))
    rows=['# 多机器人 Custom 训练：骨长条件与完整静止几何条件','',
      '## 实验定义','',
      '单种子 7；四种设置 × 两种模型，共 8 次训练。每组 5,000 次更新、batch256、1,280,000 次样本呈现。源输入都是 45 维单位骨方向，目标分别为 15 维骨长或 45 维静止骨向量。隐藏层相同，参数量 30,512 / 34,352。保留原 MLP、Adam 和坐标回归损失；两组从头训练。','',
      '每批目标严格为：64 个训练人体、64 个原训练增强人体、64 个旧 Custom、64 个本轮允许的机器人 Custom。前 21 个真实训练主体所有 12,025 帧均覆盖，主体呈现次数最大相差 1。两个模型读取同一份冻结配对，5000步和学习率安排相同。此次不使用上一轮大范围随机掌部扰动。','',
      '验证仅主体 9 的 1,796 帧；每250步检查，使用人体/旧Custom/机器人各组 MSE 权重0.5/0.25/0.25选择检查点。留出机器人既不训练，也不参与选模。原未见人体目标和测试动作不参与训练。测试每款Custom使用全部4,053帧；人体任务使用全部16,212个源目标主体不同的配对。','',
      '## A：三款机器人都参与训练','',
      '下表单位均为逐坐标 RMSE（mm）。降低为新几何组相对同协议骨长组的变化，负数表示变差。','',
      '|目标|骨长条件|完整几何条件|误差降低|显式掌部几何控制|','|---|---:|---:|---:|---:|']
    for t in ['human','old_custom']+HANDS:rows.append(f"|{t}|{rm('all',t,'length'):.3f}|{rm('all',t,'geometry'):.3f}|{change('all',t):.1f}%|{rm('all',t,'palm_geometry_control'):.3f}|")
    rows+=['','## B：逐款留出机器人','',
      '|完全留出的机器人|骨长条件|完整几何条件|误差降低|','|---|---:|---:|---:|']
    for h in HANDS:rows.append(f"|{h}|{rm('leave_'+h,h,'length'):.3f}|{rm('leave_'+h,h,'geometry'):.3f}|{change('leave_'+h,h):.1f}%|")
    rows+=['','## 各设置中的原任务表现','',
      '|设置|人体：骨长 / 几何|旧Custom：骨长 / 几何|','|---|---:|---:|']
    for s in SETTINGS:rows.append(f"|{s}|{rm(s,'human','length'):.3f} / {rm(s,'human','geometry'):.3f}|{rm(s,'old_custom','length'):.3f} / {rm(s,'old_custom','geometry'):.3f}|")
    rows+=['','## 模型选择与训练规模','',
      '|设置|骨长最佳步数|几何最佳步数|训练及验证总秒数（两模型）|','|---|---:|---:|---:|']
    for s in SETTINGS:
        v=json.loads((OUT/s/'training.json').read_text());rows.append(f"|{s}|{v['best_step']['length']}|{v['best_step']['geometry']}|{v['total_training_validation_seconds']:.1f}|")
    seenwins=sum(change('all',h)>0 for h in HANDS);heldwins=sum(change('leave_'+h,h)>0 for h in HANDS)
    rows+=['','## 证据边界','',
      f'- 完整几何组在已加入训练的三款机器人中 {seenwins}/3 款误差较低，在留出机器人中 {heldwins}/3 款误差较低。按目标分别报告，不能只挑有利平均值。',
      '- A 回答提前支持多款机器人后更换操作者的能力；B 回答本次训练未覆盖某款机器人时的外推。B 是在这三款几何已被先前实验观察过之后进行的探索性比较，仍需新外部机器人确认。',
      '- 单种子、短训不能确定最终充分训练后的优劣，也不能给出统计稳定性结论。若模型仍在最后检查点改善，则尤其不能称已收敛。',
      '- 旧冻结模型的训练预算、配对和归一化不同；历史0.495mm不作为本次同条件架构比较的基准。这里的“保留原覆盖”指训练源和目标池保留，不是完整复现旧训练日程。',
      '- 显式掌部几何控制使用同等已知目标信息，不使用测试姿态答案；其优势依赖规范化腕坐标和当前Custom静止骨架规则，不等于任意形态完整姿态恢复。',
      '- 不跑IK、不测推理延迟，不声称机器人完整链路提升。SVH沿用原URDF冲突下生成的Custom；Inspire/Ability虚拟标记沿用已获确认的定义。',
      '- 源观测和教师为既有MANO/FK协议；不将其当作真实视频噪声条件或物理操作成功。所有失败/异常数值均检查，没有丢弃测试帧。',
      '- 每帧预测、参考、源ID、序列帧号、目标ID、权重和训练配对位于 work/multi_robot_condition_pilot_20261030/；分主体、分目标、分手指、骨长、P95及最大帧指标保存在各设置 metrics.json。','']
    (RESULT/'REPORT.md').write_text('\n'.join(rows))
    print('VERIFIED',json.dumps({'seen_robot_geometry_wins':seenwins,'held_robot_geometry_wins':heldwins,'max_replay_difference_m':maxreplay}))
    print('\n'.join(rows[12:39]))

if __name__=='__main__':main()
