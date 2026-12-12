"""Verify end-to-end outputs, history replay, constraints and report all routes."""
from run import *
import csv
from common import P

def main():
    p=json.loads((OUT/'protocol.json').read_text());d=dict(np.load(ROOT/'work/expansion/data.npz'));si=np.flatnonzero(d['usage']=='test_unseen');ids=d['ids'][si]
    assert sha(ROOT/'work/expansion/data.npz')==p['data_sha256'] and sha(NEW/'protocol.json')==p['new_training_protocol_sha256']
    assert sha(DET/'observations21.npz')==p['linker_observations_sha256']
    for f,h in p['code_sha256'].items():assert sha(ROOT/f)==h
    for record in p['weights'].values():assert sha(Path(record['path']))==record['sha256']
    rows=[];allresults={};verification={};aggregates={};worstrows=[];latency_outliers=[]
    for hand in HANDS:
        out=OUT/hand;cfg=p['hands_config'][hand];complete=json.loads((out/'complete.json').read_text());r=json.loads((out/'metrics.json').read_text());replay=json.loads((out/'replay.json').read_text())
        assert sha(out/'geometry.npz')==cfg['geometry_sha256'] and sha(out/'model_audit.json')==cfg['model_audit_sha256']
        for f,h in complete['hashes'].items():assert sha(out/f)==h
        for info in cfg['historical'].values():assert sha(Path(info['path']))==info['sha256']
        m,rest,C,audit=setup(hand,d);assert sha(Path(audit['urdf']))==cfg['urdf_sha256']
        refhuman=pose_from_rot(d['world_rotations'][si],rest);ref=refhuman@C.T
        human=np.load(out/'human_outputs.npz');assert np.array_equal(human['source_ids'],ids)
        assert np.max(abs(human['reference_m']-refhuman))<1e-12
        maxfk=0.;full_outputs={}
        for route in ROUTES:
            z=np.load(out/f'{route}.npz');assert np.array_equal(z['source_ids'],ids) and len(z['source_ids'])==4053
            pts=z['prediction_robot_m'];target=z['target_robot_m'];q=z['q_full'];u=z['u'];v=r[route]
            assert all(np.isfinite(z[k]).all() for k in ['prediction_robot_m','target_robot_m','reference_robot_m','q_full','u','seconds'])
            assert np.max(abs(z['reference_robot_m']-ref))<1e-12
            expected=ref if route=='reference' else human[route+'_m']@C.T
            assert np.max(abs(target-expected))<1e-6
            assert np.max(abs(q-(u@m.A.T+m.b)))<1e-12
            violation=float(max(0,np.max(m.full_lo-q),np.max(q-m.full_hi)))
            assert violation<1e-10 and abs(violation-v['max_limit_violation_rad'])<1e-10
            assert np.all(u>=m.lo-1e-12) and np.all(u<=m.hi+1e-12)
            assert int((~z['success']).sum())==v['nonconverged'] and int(z['fallback'].sum())==v['fallback']
            assert np.all(z['nfev']<=40) and np.all(z['seconds']>=0)
            assert np.max(abs(z['seconds'][:,:4].sum(1)-z['seconds'][:,4]))<1e-9
            residual=np.concatenate([(pts-target).reshape(len(si),-1),((pts[:,1:]-pts[:,P[1:]])-(target[:,1:]-target[:,P[1:]])).reshape(len(si),-1)],axis=1)
            assert np.max(abs(np.linalg.norm(residual,axis=1)-z['objective_norm_m']))<1e-10
            for field,truth in [('tracking',target),('end_to_end',ref)]:
                value=float(np.sqrt(np.mean(((pts-truth)*1000)**2)))
                assert abs(value-v[field]['coordinate_rmse_mm'])<1e-9
            if route!='reference':assert abs(metrics(human[route+'_m'],refhuman)['coordinate_rmse_mm']-v['human']['coordinate_rmse_mm'])<1e-9
            for k,idx in [('preprocess',0),('decode',1),('transform',2),('ik',3),('total',4)]:
                ms=z['seconds'][:,idx]*1000
                for stat,value in [('mean',ms.mean()),('p95',np.quantile(ms,.95)),('max',ms.max())]:assert abs(float(value)-v['latency_ms'][k][stat])<1e-9
            err=np.linalg.norm(pts-ref,axis=-1).mean(1)*1000
            for i in sorted(set([0,len(si)-1,int(np.argmax(err))])):
                pts2,q2=m.forward(u[i]);maxfk=max(maxfk,float(np.max(abs(pts2-pts[i]))));assert np.max(abs(q2-q[i]))<1e-12
            full_outputs[route]=pts
            for i in np.argsort(err)[-10:][::-1]:worstrows.append({'hand':hand,'route':route,'source_id':str(ids[i]),'row':int(i),'mpjpe_mm':float(err[i]),'success':bool(z['success'][i]),'nfev':int(z['nfev'][i])})
            for i in np.argsort(z['seconds'][:,4])[-3:][::-1]:latency_outliers.append({'hand':hand,'route':route,'source_id':str(ids[i]),'row':int(i),'milliseconds':dict(zip(['preprocess','decode','transform','ik','total'],(z['seconds'][i]*1000).tolist())),'nfev':int(z['nfev'][i]),'success':bool(z['success'][i])})
            if route in cfg['historical']:
                _,o=prior_arrays(hand,route,ids);delta=float(np.max(abs(pts-o['prediction'])))
                assert delta<1e-6 and abs(delta-replay[route]['point_max_abs_m'])<1e-12
                assert replay[route]['input_max_abs_m']<1e-6
            row={'hand':hand,'route':route,'human_rmse_mm':None if route=='reference' else v['human']['coordinate_rmse_mm'],
                 'tracking_rmse_mm':v['tracking']['coordinate_rmse_mm'],'end_to_end_rmse_mm':v['end_to_end']['coordinate_rmse_mm'],
                 'end_to_end_mpjpe_mm':v['end_to_end']['mpjpe_mm'],'end_to_end_p95_frame_mpjpe_mm':v['end_to_end']['p95_frame_mpjpe_mm'],
                 'end_to_end_max_frame_mpjpe_mm':v['end_to_end']['max_frame_mpjpe_mm'],'nonconverged':v['nonconverged'],'fallback':v['fallback'],
                 'limit_active_frames':v['limit_active_frames'],'max_limit_violation_rad':violation,'max_coupling_residual_rad':v['max_coupling_residual_rad'],
                 'over_60hz':v['over_60hz'],'over_100hz':v['over_100hz']}
            for stage,stats in v['latency_ms'].items():
                for key,value in stats.items():row[f'{stage}_{key}_ms']=value
            rows.append(row)
        assert maxfk<1e-10
        verification[hand]={'frames_per_route':4053,'routes':10,'hashes_and_identities_match':True,'reference_unchanged':True,
          'constraint_checks_passed':True,'objective_recomputed':True,'sample_fk_max_abs_m':maxfk,'history_replay':replay,
          'all_samples_retained':True,'effective_dof':len(m.active),'locked':getattr(m,'locked',{})}
        allresults[hand]=r;aggregates[hand]={}
        for mode in ['legacy','length','geometry']:
            agg={}
            for field in ['human','tracking','end_to_end']:
                vals=[r[f'{mode}_{s}'][field]['coordinate_rmse_mm'] for s in SEEDS]
                agg[field]={'mean_mm':float(np.mean(vals)),'seed_std_mm':float(np.std(vals,ddof=1)),'per_seed_mm':vals}
            agg['nonconverged_per_seed']=[r[f'{mode}_{s}']['nonconverged'] for s in SEEDS]
            aggregates[hand][mode]=agg
        aggregates[hand]['reference_end_to_end_mm']=r['reference']['end_to_end']['coordinate_rmse_mm']
        # Pair-aligned comparison: how much output changes under the same source, not additive error decomposition.
        comparisons={}
        for older,newer in [('legacy','geometry'),('length','geometry')]:
            comparisons[older+'_to_'+newer]={}
            for seed in SEEDS:
                a=full_outputs[f'{older}_{seed}'];b=full_outputs[f'{newer}_{seed}']
                ea=np.linalg.norm(a-ref,axis=-1).mean(1);eb=np.linalg.norm(b-ref,axis=-1).mean(1)
                comparisons[older+'_to_'+newer][str(seed)]={'frames_lower_end_mpjpe':int((eb<ea).sum()),'frames_higher_end_mpjpe':int((eb>ea).sum()),'output_difference_rmse_mm':float(np.sqrt(np.mean(((a-b)*1000)**2)))}
        dump(RESULT/f'{hand}_paired_comparison.json',comparisons)
    dump(RESULT/'verification.json',{'status':'passed','hands':verification,'total_ik_frames':4*10*4053,'no_dropped_frames':True,'threshold_m':1e-6})
    dump(RESULT/'aggregate.json',aggregates);dump(RESULT/'worst_cases.json',worstrows);dump(RESULT/'latency_outliers.json',latency_outliers)
    historical_baselines={}
    linker_ref=np.load(OUT/'linker/geometry.npz')['reference_robot_m']
    for name in ['direct_dex_vector_A','direct_dex_vector_B','dex_vector_A','dex_vector_B','s2h_seed7','s2h_seed17','s2h_seed27']:
        path=DET/'robot_outputs'/f'{name}.npz';z=np.load(path);order={v:i for i,v in enumerate(z['source_id'])};ix=np.array([order[s] for s in ids])
        assert np.max(abs(z['reference16'][ix]-linker_ref))<1e-12
        score=metrics(z['points16'][ix],linker_ref)
        historical_baselines[name]={'coordinate_rmse_mm':score['coordinate_rmse_mm'],'mpjpe_mm':score['mpjpe_mm'],'frames':len(ix),'failed':int(z['failed'][ix].sum()),'source_path':str(path),'sha256':sha(path),'timing_remeasured':False}
    dump(RESULT/'linker_historical_baselines.json',historical_baselines)
    with (RESULT/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# 新权重机器人 IK 完整链路复验','',
      '## 范围和公平性','',
      'LinkerHand、Inspire、Ability、SVH 四款手；各4,053个未见源主体帧。每款同时运行历史冻结骨长模型、加入三款Custom后重训的骨长模型、新完整几何模型，各三个种子，以及参考Custom→相同IK。共162,120次正式IK求解；不丢弃失败帧。','',
      '三类权重都在本轮重新逐帧推理并进入同一IK，历史结果保留用于逐样本重复运行核验。只有“重训骨长 vs 新几何”是相同训练预算/数据的表示对照；“历史冻结 vs 新权重”同时包含训练覆盖和训练流程变化，不能将全部收益归给几何条件。','',
      '源骨架→解码Custom→固定刚性坐标变换→原hybrid位置+骨向量IK。原限位/mimic、max_nfev40、TRF及逐帧初值均未改变。参考组只用于诊断，不是在线方法，也不保证全局最优。人体、实际输入跟踪与最终参考误差不能相加。','',
      '## 端到端误差','',
      '逐坐标RMSE，mm；学习路线为三个种子的均值±样本标准差。统一参考为同姿态Custom FK，经相同坐标变换后得到的目标点，不是参考组机器人输出。','',
      '|机器人|历史冻结|重训骨长|新几何|参考Custom→IK|','|---|---:|---:|---:|---:|']
    for hand,a in aggregates.items():
        cells=[f"{a[m]['end_to_end']['mean_mm']:.3f} ± {a[m]['end_to_end']['seed_std_mm']:.3f}" for m in ['legacy','length','geometry']]
        lines.append('|'+hand+'|'+'|'.join(cells)+f"|{a['reference_end_to_end_mm']:.3f}|")
    lines+=['','## 结果解读','',
      '与此前没有训练这些新Custom的冻结模型相比，三款新手的完整链路有明显改善。LinkerHand原已覆盖，机器人端变化很小。主要收益来自新目标训练覆盖与更充分训练，不能全部归因于完整几何条件。','',
      '在相同训练数据和预算下，新几何与重训骨长的端到端均值只相差约0.0001–0.0025mm；本轮不支持新几何在机器人末端有实质额外优势。人体阶段的改善仍然成立，但不能直接宣称会等比例传递到机器人。','',
      '参考Custom→IK仍有明显残差。它说明当前目标对应、机器人可达范围与所用目标函数/局部求解流程共同限制了端到端误差；不能仅凭该组就断言这是硬件不可突破的下限。',
      '', '![分阶段与端到端比较](chain_comparison.png)']
    lines+=['','## 原LinkerHand外部基线历史成绩','',
      '为与此前论文比较衔接，以下从原确定性实验的逐样本输出重新核算，并核对相同源ID和参考坐标。此处没有重新运行外部基线或重测其耗时，也没有将这些数值外推到三款新手。A/B是同一Vector方法的配置，不计作独立论文。','',
      '|历史路线|最终参考逐坐标RMSE mm|','|---|---:|']
    for name,v in historical_baselines.items():lines.append(f"|{name}|{v['coordinate_rmse_mm']:.3f}|")
    lines+=['','direct_dex：源观测直接到机器人；dex_vector：经Custom再进入机器人后端；s2h：此前原生训练与骨架适配的Semantics2Hands路线。具体定义沿用原实验，不在本轮重新声称更严格复现。']
    lines+=['','## 分阶段误差','', '|机器人|路线|人体RMSE|机器人跟踪实际输入RMSE|最终参考RMSE|','|---|---|---:|---:|---:|']
    for hand,a in aggregates.items():
        for mode in ['legacy','length','geometry']:lines.append(f"|{hand}|{mode}|{a[mode]['human']['mean_mm']:.3f}|{a[mode]['tracking']['mean_mm']:.3f}|{a[mode]['end_to_end']['mean_mm']:.3f}|")
    lines+=['','## 未收敛和约束','', '|机器人|历史冻结（7/17/27）|重训骨长（7/17/27）|新几何（7/17/27）|参考组|','|---|---|---|---|---:|']
    for hand,a in aggregates.items():lines.append('|'+hand+'|'+'|'.join('/'.join(map(str,a[m]['nonconverged_per_seed'])) for m in ['legacy','length','geometry'])+f"|{allresults[hand]['reference']['nonconverged']}|")
    lines+=['','所有样本检查原完整关节限位及线性耦合，数值阈值分别1e-10rad和1e-12rad。满足约束不代表准确或收敛；未收敛帧全部保留。SVH的原URDF对掌mimic与限位矛盾仍使该坐标锁定零，9个名义驱动仅8个可行维度；该结果不能代表解除此矛盾后的实物9DOF性能。Inspire/Ability的刚性虚拟末节标记沿用已批准定义，没有新增自由度。','',
      '## 同轮单帧延迟','',
      f"CPU：{p['environment']['cpu']}；Python {p['environment']['python']}。LinkerHand保留历史dex_env的NumPy1.26.4/SciPy1.15.3，其余三款保留历史系统NumPy1.21.5/SciPy1.8.0。每款手内部所有路线环境相同，但跨手计时不是统一数值库的受控比较。BLAS/OpenMP线程均为1，PYTHONHASHSEED=0，不绑定特定核心，不是独占CPU环境。每路线IK后端预热20次，网络在计时前完成批量一致性计算；10条路线逐帧循环交错。",'',
      '时间包含特征计算、单帧网络、坐标转换和IK；不含采集、源姿态估计/规范化、模型加载、离线参考和文件写入。参考组只计IK。以下为本轮同条件观测，不能证明系统具有硬实时保证；历史计时不与本轮择优拼接。','',
      '|机器人|路线|总均值/P95/最大 ms|超过60Hz预算|超过100Hz预算|','|---|---|---|---:|---:|']
    for row in rows:lines.append(f"|{row['hand']}|{row['route']}|{row['total_mean_ms']:.3f}/{row['total_p95_ms']:.3f}/{row['total_max_ms']:.3f}|{row['over_60hz']}|{row['over_100hz']}|")
    lines+=['','各阶段延迟的均值、P95、最大值见summary.csv。模型加载和后端构建（含检查）的一次性开销单独保存在protocol.json，不混入稳态单帧延迟。','',
      '## 历史对齐与解释边界','',
      '- LinkerHand对齐此前确定性复验的ours_seed7/17/27及reference_custom；其余三款对齐此前cross_robot_custom结果。参考、输入和机器人输出逐样本核验，最大坐标差必须小于原1e-6m阈值，不放宽。详见verification.json及各hand_replay.json。',
      '- 首次LinkerHand重放因运行库及观测数值路径不一致而停止，原因已用独立对照定位；首次输出保留，不纳入本轮成绩。恢复历史环境和冻结观测，仍按原阈值复验。见REPLAY_ENVIRONMENT_DIAGNOSIS.md。',
      '- 原人体阶段改善并不等于机器人端同等幅度改善。参考Custom本身可能超出机器人运动学可达范围，且该局部求解器可能达到评估上限；参考组有残差不能自动归因于硬件唯一极限。',
      '- 同一路线三个种子的变化用于重复性描述；均值差异不能直接写成显著收益。逐帧优劣计数、输出变化与完整指标均保留。',
      '- 本轮是离线运动学验证，没有真实机器人执行、物理时间序列或抓握评估。未训练机器人泛化不由本轮证明。',
      '- 所有原权重、原协议和旧结果保留；没有重新训练或按测试调IK参数。','',
      '## 文件','',
      '- summary.csv / aggregate.json：分路线、分阶段误差和计时。',
      '- *_metrics.json：各主体、手指、末节、骨长、P95、最大误差、约束与失败。',
      '- *_paired_comparison.json / worst_cases.json：相同帧对照与高误差样本。',
      '- latency_outliers.json：每条路线三个最慢帧的分阶段耗时、ID及求解状态。',
      '- same_frame_median.png / same_frame_worst.png：同源帧、固定seed7的新旧路线；按四款手和三种子的几何路线平均末端误差选取中位/最难帧，所有面板采用共同米制尺度。',
      '', '![相同中位源帧](same_frame_median.png)', '', '![相同最困难源帧](same_frame_worst.png)', '',
      '- work/multi_robot_ik_revalidation_matched_20261030/<hand>/：每条路线的完整输入、参考、输出、主动/完整关节、状态、耗时和身份信息。','']
    (RESULT/'REPORT.md').write_text('\n'.join(lines))
    print('VERIFIED',json.dumps(aggregates,indent=2))

if __name__=='__main__':main()
