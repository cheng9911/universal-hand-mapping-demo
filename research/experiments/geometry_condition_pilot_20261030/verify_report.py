"""Recompute evidence from saved outputs; do not train or select test parameters."""
from pilot import *

def main():
    p=json.loads((OUT/'protocol.json').read_text());r=json.loads((OUT/'results.json').read_text())
    hist=json.loads((OUT/'history.json').read_text());d=dict(np.load(ROOT/'work/expansion/data.npz'))
    assert sha(Path(__file__).parent/'pilot.py')==p['source_code_sha256']
    assert sha(ROOT/'work/expansion/data.npz')==p['data_sha256']
    for name,h in r['hashes'].items():assert sha(OUT/name)==h
    for hand,h in p['target_files'].items():assert sha(ROOT/f'work/cross_robot_custom_20261030/{hand}/geometry.npz')==h
    c=np.load(OUT/'split_and_coverage.npz');tr=c['train_indices'];va=c['validation_indices'];te=c['test_indices']
    assert len(tr)==12025 and len(va)==1796 and len(te)==4053
    assert (c['train_presentations'][tr]>0).all() and not c['train_presentations'][np.r_[va,te]].any()
    counts=[int(c['train_presentations'][d['subject']==s].sum()) for s in p['subjects']]
    assert len(set(counts))==1
    vi=c['validation_source_indices'];rests=c['validation_target_rest_m'];ref=c['validation_reference_m'];n=len(va)
    lf=features(d['source'][vi],rests,'length')
    assert np.max(abs(lf[:n]-lf[n:]))<1e-12
    assert np.max(abs(features(d['source'][vi],rests,'geometry')[:n]-features(d['source'][vi],rests,'geometry')[n:]))>0
    bound=np.sqrt(np.mean(((ref[:n]-ref[n:])/2)**2))*1000
    assert abs(bound-r['length_input_collision_rmse_lower_bound_mm'])<1e-10
    maxreplay=0.;nets={}
    for m in ['length','geometry']:
        chosen=min(hist,key=lambda x:x[m])['epoch'];assert chosen==r['best_epoch'][m]
        net=MLP(60 if m=='length' else 90,128,48,SEED);z=np.load(OUT/f'{m}_best.npz')
        for k in PARAMS:setattr(net,k,z[k])
        nets[m]=net
        val=metrics(infer(net,d['source'][vi],rests,m),ref)['coordinate_rmse_mm']
        assert abs(val-r['validation'][m]['coordinate_rmse_mm'])<1e-9
    for target,entries in r['test'].items():
        a=np.load(OUT/f'{target}_outputs.npz');assert np.array_equal(a['source_ids'],d['ids'][te])
        rest=np.broadcast_to(a['target_rest_m'],(len(te),16,3))
        assert np.max(abs(pose_from_rot(d['world_rotations'][te],rest)-a['reference_m']))<1e-12
        for method,entry in entries.items():
            pred=a[method+'_m'];assert np.isfinite(pred).all()
            measured=np.sqrt(np.mean(((pred-a['reference_m'])*1000)**2))
            assert abs(measured-entry['coordinate_rmse_mm'])<1e-9
        for m,net in nets.items():
            delta=float(np.max(abs(infer(net,a['source_m'],rest,m)-a[m+'_m'])))
            maxreplay=max(maxreplay,delta);assert delta<1e-12
        if target!='old_custom':
            previous=np.load(ROOT/f'work/cross_robot_custom_20261030/{target}/human_outputs.npz')
            assert np.max(abs(previous['reference_m']-a['reference_m']))<1e-12
            assert np.max(abs(previous['prediction_seed7_m']-a['old_frozen_seed7_m']))<1e-12
    v={'status':'passed_artifact_and_protocol_checks_not_a_production_upgrade',
       'all_training_frames_covered':True,'subject_presentations_equal':True,
       'validation_and_test_not_trained':True,'models_selected_only_by_validation':True,
       'sample_count_per_target':4053,'all_output_hashes_match':True,
       'same_references_and_old_frozen_predictions_as_previous_run':True,
       'max_prediction_replay_difference_m':maxreplay,'single_seed':True,'robot_ik_run':False}
    dump(RESULT/'verification.json',v)
    def rm(t,m):return r['test'][t][m]['coordinate_rmse_mm']
    lines=['# 目标静止骨向量条件：小规模可行性验证','',
      '**结论：完整目标几何条件明显改善三款新 Custom 的人体映射，值得继续研究；本次网络尚不能替代原模型。一个利用相同几何信息的显式重建控制比新 MLP 更准确，应优先考虑几何重建加学习残差，而非直接扩大黑盒网络。**','',
      '## 冻结设计','',
      '单种子 7、30 轮。源端仍为原 45 维单位方向；仅改变目标条件为 15 维骨长或 45 维静止骨向量。两组使用完全相同的动作、合成目标、样本顺序、隐藏层宽度、优化器和学习率；输入维数变化使参数量略有不同。均从头训练，不修改原权重。','',
      '训练覆盖全部 21 主体、12,025 帧，每轮遍历全部帧并将每主体循环补齐到最大主体帧数，实现主体均衡。验证仅主体 9 的 1,796 帧；测试仅 10、11、24、25、26 的全部 4,053 帧。三款 Custom 与旧 Custom 均不进入本次训练或验证选择。','',
      '合成目标仅从训练平均人体静止骨架出发：各骨长独立乘 Uniform(0.5,2)，五根腕到指根骨向量施加固定规则的随机旋转；其他骨段静止方向不变。范围在本次训练前冻结，不按测试误差选择。这是工程几何覆盖，不是声称符合 MANO 形态流形的新增人体数据。该验证是在已观察前轮机器人失效之后设计，仍需新的机器人/形态作未来确认集。','',
      f"每组更新 {r['updates']['length']:,} 次、样本呈现 {r['presentations_per_model']:,} 次；参数量骨长组 {r['parameter_counts']['length']:,}、几何组 {r['parameter_counts']['geometry']:,}。训练优化步骤累计时间分别 {r['train_seconds_by_model']['length']:.2f}、{r['train_seconds_by_model']['geometry']:.2f} 秒；整体训练/验证约 {r['wall_train_seconds']:.2f} 秒。不是推理速度测量。",'',
      '## 测试结果','',
      '逐坐标 RMSE，mm。前两列为本次同训练协议的直接对照；旧模型列仅为历史参考，不能将全部改善归因于输入变化。所有帧保留。','',
      '|目标|新训骨长条件|新训完整几何条件|相对骨长组降低|原冻结 seed 7|显式掌部几何重建控制|',
      '|---|---:|---:|---:|---:|---:|']
    for t in r['test']:
        lines.append(f"|{t}|{rm(t,'length'):.3f}|{rm(t,'geometry'):.3f}|{100*(1-rm(t,'geometry')/rm(t,'length')):.1f}%|{rm(t,'old_frozen_seed7'):.3f}|{rm(t,'palm_geometry_control'):.3f}|")
    lines += ['', '## 输入缺失的独立证据','',
      f"验证集中每个动作配两个骨长相同、掌部方向不同的目标。骨长组输入相同，正确输出不同，因此任何确定性骨长模型在该成对集合上的逐坐标 RMSE 下界为 {bound:.3f} mm。实际骨长组 {r['validation']['length']['coordinate_rmse_mm']:.3f} mm，几何组 {r['validation']['geometry']['coordinate_rmse_mm']:.3f} mm。该下界只适用于这个成对验证集合，不是三款机器人测试集的下界。",'',
      '## 显式几何控制为什么更好','',
      '控制组把五根腕到指根方向直接设为目标静止方向，其余方向沿用源观测，再乘目标骨长沿人体树重建。它不读取源测试姿态或目标参考。当前教师的腕旋转为单位阵，因此指根布局可以直接由目标静止几何确定；Custom 的其余静止方向又统一为训练人体平均方向。这使该控制在当前模型定义下很有优势。','',
      '控制在本轮测试前已写入冻结协议；它不证明任意静止方向、任意旋转语义或原始视频观测都可如此准确，也不输出完整关节旋转。它说明应先使用已知运动学结构，再考虑让网络学习剩余差异。单纯增加网络几何输入虽有收益，却尚无优于这个显式控制的证据。','',
      '## 升级判断与限制','',
      '- 方向可行：支持增加目标几何信息；三款新目标均改善，且没有目标专用训练。',
      '- 暂不替换旧模型：原 Custom 上新几何模型 4.551 mm，原模型 0.495 mm，存在明显退化。',
      '- 建议下一步验证显式几何重建＋小型残差网络，保留原人体与旧 Custom 的训练覆盖；将原任务不退化作为模型选择条件的一部分。',
      '- 尚未做多种子、真实传感噪声、机器人 IK、实时性或新外部机器人确认。本轮不支持完整机器人链路收益与严格形态不变性结论。',
      '- 全部结果、逐主体指标、骨长误差、末节误差、P95/最大帧误差在 results.json；逐样本输出、权重和训练覆盖在 work/geometry_condition_pilot_20261030/。',
      '- 本轮没有修改论文、原模型、旧实验协议或机器人 URDF。','']
    (RESULT/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(v,indent=2));print('\n'.join(lines[12:22]))

if __name__=='__main__':main()
