"""Verify all saved samples and report failures as well as successful solves."""
from run import *
import subprocess,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
RESULTS=Path(__file__).parent/'results'
DISPLAY={'inspire':'Inspire Hand','ability':'Ability Hand','svh':'SCHUNK SVH'}

def main():
    RESULTS.mkdir(exist_ok=True);d=dict(np.load(ROOT/'work/expansion/data.npz'));ix=np.flatnonzero(d['usage']=='test_unseen');subjects=d['subject'][ix]
    validation={};summary=[];humanrows=[];framerows=[];diagnostics={};bank={}
    oldrest=d['target_rest'][d['target_group']=='custom'][0];oldref=pose_from_rot(d['world_rotations'][ix],oldrest);old={}
    for seed in SEEDS:
        net,norm=load_net(BASE/f'ours_retrain/models/D_seed{seed}.npz');old[str(seed)]=metrics(predict(net,norm,features(d['source'][ix],np.broadcast_to(lengths(oldrest),(len(ix),15)))),oldref)
    for name in DISPLAY:
        out=OUT/name;done=json.loads((out/'complete.json').read_text());cfg=json.loads((out/'protocol.json').read_text());manifest=json.loads((out/'run_manifest.json').read_text())
        assert sha(out/'protocol.json')==manifest['protocol_sha256'];assert sha(PATHS[name])==cfg['urdf_sha256'];assert sha(ROOT/'work/expansion/data.npz')==cfg['data_sha256']
        for file,h in done['hashes'].items():assert sha(out/file)==h
        for file,h in manifest['run_code_sha256'].items():assert sha(Path(__file__).parent/file)==h
        for seed in SEEDS:assert sha(BASE/f'ours_retrain/models/D_seed{seed}.npz')==cfg['weights'][str(seed)]
        h=dict(np.load(out/'human_outputs.npz'));g=dict(np.load(out/'geometry.npz'));m=Model(PATHS[name]);m.set_sites(sites_for(name,m,g['virtual_marker_ratios'],cfg['virtual_markers_authorized']))
        assert np.array_equal(h['source_ids'],d['ids'][ix]) and np.array_equal(h['source_indices'],ix)
        assert np.isfinite(h['reference_m']).all()
        rm=json.loads((out/'robot_metrics.json').read_text());hm=json.loads((out/'human_metrics.json').read_text());audit=json.loads((out/'geometry_audit.json').read_text())
        # Post-hoc explanatory control only: no target-specific fitting or tuning.
        geometric=reconstruct(dirs(h['source_canonical_m']),np.broadcast_to(g['target_lengths_m'],(len(ix),15)))
        diag=dict(label='post-hoc explanatory controls, not model selection',same_length_reference_difference=metrics(h['reference_m'],h['length_only_control_reference_m']),geometric_reconstruction_vs_custom=detail(geometric,h['reference_m'],subjects),geometric_reconstruction_vs_length_only=detail(geometric,h['length_only_control_reference_m'],subjects),known_training_custom_same_frozen_network=old)
        diagnostics[name]=diag;bank[name]=(h,g,rm,hm,audit)
        for seed in SEEDS:
            native=h[f'prediction_seed{seed}_m'];assert np.isfinite(native).all();m1=detail(native,h['reference_m'],subjects)
            assert abs(m1['coordinate_rmse_mm']-hm[str(seed)]['custom']['coordinate_rmse_mm'])<1e-10
            humanrows.append(dict(hand=name,seed=seed,**{k:v for k,v in m1.items() if not isinstance(v,dict)}))
            err=np.linalg.norm(native-h['reference_m'],axis=-1).mean(1)*1000
            for k in range(len(ix)):framerows.append(dict(hand=name,seed=seed,source_id=str(h['source_ids'][k]),subject=int(subjects[k]),frame=int(h['frame'][k]),sequence=str(h['sequence'][k]),human_mpjpe_mm=float(err[k])))
        for key in [str(s) for s in SEEDS]+['reference']:
            z=dict(np.load(out/f'robot_{key}.npz'));assert np.array_equal(z['source_ids'],h['source_ids'])
            assert len(z['u'])==4053 and np.isfinite(z['prediction_robot_m']).all() and np.isfinite(z['q_full']).all()
            couplingerr=float(np.max(abs(z['q_full']-z['u']@m.A.T-m.b)));lim=float(max(0,np.max(m.full_lo-z['q_full']),np.max(z['q_full']-m.full_hi)));assert couplingerr<1e-12 and lim<1e-10
            end=metrics(z['prediction_robot_m'],z['reference_robot_m']);assert abs(end['coordinate_rmse_mm']-rm[key]['end_to_end']['coordinate_rmse_mm'])<1e-10
            summary.append(dict(hand=name,route=key,human_rmse_mm=0.0 if key=='reference' else hm[key]['custom']['coordinate_rmse_mm'],tracking_rmse_mm=rm[key]['input_tracking']['coordinate_rmse_mm'],end_to_end_rmse_mm=end['coordinate_rmse_mm'],end_to_end_mpjpe_mm=end['mpjpe_mm'],nonconverged=int((~z['success']).sum()),fallback=int(z['fallback'].sum()),max_limit_violation_rad=lim,max_coupling_residual_rad=couplingerr,total_mean_ms=rm[key]['latency_ms']['total']['mean'],total_p95_ms=rm[key]['latency_ms']['total']['p95'],total_max_ms=rm[key]['latency_ms']['total']['max']))
        validation[name]=dict(frames=4053,robot_routes=4,network_seeds=3,all_ids_match=True,all_hashes_match=True,all_samples_finite=True,limits_and_couplings_verified=True,effective_dof=len(m.active),declared_dof=len(m.declared_active),known_constraints=audit['locked_actuators'])
        for f in ['geometry_audit.json','protocol.json','human_metrics.json','robot_metrics.json','complete.json','run_manifest.json']:
            shutil.copy2(out/f,RESULTS/f'{name}_{f}')
    for name,rows in [('summary',summary),('human_metrics',humanrows),('human_per_frame',framerows)]:
        dest=(OUT if name=='human_per_frame' else RESULTS)/f'{name}.csv'
        with dest.open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump(RESULTS/'diagnostics.json',diagnostics)
    dump(RESULTS/'verification.json',dict(status='numerical_and_artifact_checks_passed_not_an_accuracy_acceptance',hands=validation,known_custom_control=old,execution_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),frozen_weights=True,retrained=False))
    shutil.copy2(OUT/'legacy_adapter_parity.json',RESULTS/'legacy_adapter_parity.json')
    doc=['# 冻结网络跨灵巧手验证（2026-10-30）','', '**结论：三款模型的完整链路均已运行，但现有仅骨长条件网络未保持原有 Custom 的映射精度，不能据此宣称任意 URDF 直接接入即可准确免重训迁移。**','', '本轮使用原 5 个未见主体的全部 4,053 帧，三个原冻结种子（7/17/27），共 36,477 次人体预测与 48,636 次机器人求解（含每款参考 Custom 诊断组）。不重训、不改权重、不按测试答案调参；保留全部失败和残差。新实验不替换原论文结果。','', '## 模型与对应点','', '|模型|URDF 独立驱动|严格可行驱动维数|虚拟末节标记|超出既有训练目标骨长范围的边数/15|','|---|---:|---:|---:|---:|']
    for n,(h,g,rm,hm,a) in bank.items():doc.append(f"|{DISPLAY[n]}|{len(a['declared_actuators'])}|{len(a['effective_actuators'])}|{sum(s['kind']=='virtual_distal_origin' for s in a['sites'])}|{len(a['edges_outside_training_range'])}|" )
    doc+=['','Inspire 和 Ability 均为 6 个独立驱动；并不是三款驱动数各不相同。使用本地左手 URDF，保留所有 fixed、mimic、关节限位及 mimic 偏移。SVH 的 `left_hand_j5 = left_hand_Thumb_Opposition`，但 j5 范围为 [-0.98786,0]、对掌范围为 [0,0.9879]，交集仅 {0}。本轮固定该坐标为零，属于原文件的严格约束结果，不是人为取消耦合；因此这不是有效 9 维 SVH 实物性能结论。','', '经用户批准，缺少第三个关节原点的手指采用刚性虚拟末节标记。比例仅由 21 个训练主体 MANO 静止骨架的中节长度/(中节+真实网格末节长度)计算；标记位于原 URDF 中间关节到指尖偏移线段上，不增加关节或驱动。拇指选择沿链前三个不重合的关节原点；Ability 缺少第三点，使用相同明确标记的比例规则。所有对应在 `*_geometry_audit.json` 中逐点列出，虚拟点不冒充物理关节。','', 'Custom 仍是人体 16 点拓扑：腕到指根布局来自对齐后的机器人；其余骨段使用训练人体平均方向与机器人长度。腕原点采用 URDF 根原点，未按测试表现重新平移。中性构型使用可行独立零位并保留 mimic 偏移。未见 Custom 具有与旧目标不同的长度与掌部几何。','', '## 人体阶段：逐坐标 RMSE（mm）','', '|目标|seed 7|seed 17|seed 27|','|---|---:|---:|---:|']
    doc.append('|原训练 Custom（同批源帧控制）|'+'|'.join(f"{old[str(s)]['coordinate_rmse_mm']:.3f}" for s in SEEDS)+'|')
    for n,(_,_,_,hm,_) in bank.items():doc.append('|'+DISPLAY[n]+'|'+'|'.join(f"{hm[str(s)]['custom']['coordinate_rmse_mm']:.3f}" for s in SEEDS)+'|')
    doc+=['', '## 机器人完整链路','', '所有数值为 mm；人体、实际输入跟踪与统一参考误差不可相加。参考组使用离线同姿态 Custom 输入同一后端，仅作诊断，不是在线方法或全局可达下界。','', '|模型|路线|人体 RMSE|机器人跟踪实际输入 RMSE|机器人相对参考 RMSE|未收敛/4053|','|---|---|---:|---:|---:|---:|']
    for r in summary:doc.append(f"|{DISPLAY[r['hand']]}|{r['route']}|{r['human_rmse_mm']:.3f}|{r['tracking_rmse_mm']:.3f}|{r['end_to_end_rmse_mm']:.3f}|{r['nonconverged']}|")
    doc+=['', '全部输出满足本轮 URDF 限位及线性耦合的数值阈值；达到迭代上限的样本照常保留，不能称为求解收敛。约束满足并不代表目标运动准确。','', '## 原因诊断','', '预先冻结的同骨长控制：将所有静止方向替换为训练平均人体方向，保留原目标骨长。网络输入和输出不变，仅离线参考改变，用于暴露骨长描述符缺失的掌部方向信息。它不是偷偷修正后的主结果，也不是完整的因果误差分解。','', '|目标|Custom 与同骨长参考之间 RMSE|同骨长控制网络 RMSE（7/17/27）|同骨长控制直接方向重建 RMSE（事后诊断）|','|---|---:|---|---:|']
    for n,(_,_,_,hm,_) in bank.items():doc.append('|'+DISPLAY[n]+'|'+f"{diagnostics[n]['same_length_reference_difference']['coordinate_rmse_mm']:.3f}"+'|'+' / '.join(f"{hm[str(s)]['length_only_control']['coordinate_rmse_mm']:.3f}" for s in SEEDS)+'|'+f"{diagnostics[n]['geometric_reconstruction_vs_length_only']['coordinate_rmse_mm']:.3f}"+'|')
    doc+=['', '两类问题同时存在：部分目标骨长位于既有训练覆盖之外；目标骨长没有编码手掌布局。即使同骨长方向控制，网络仍有明显误差，说明仅改变掌部朝向不能解决全部问题。当前证据支持需要更充分的目标几何条件与训练覆盖，但没有通过受控重训练分离各因素的因果贡献。','', '另保存事后解释性“骨方向×目标骨长直接重建”控制：同骨长标准方向参考下仅约 0.44–0.52 mm，而网络仍为数毫米到十余毫米，表明当前网络对新目标尺寸组合的泛化是实际瓶颈；该控制不等价于保留机器人掌部布局的完整 Custom 任务，不能冒充主方法新结果。见 `diagnostics.json`，不用于选择参数或替换主方法。','', '## 耗时','', '单线程、同机普通调度；每路预热20次，逐帧交错测量。总耗时包括特征、单帧网络、坐标转换与 IK；不包括采集、姿态估计/坐标归一化、模型初始化及离线教师。此次计时为功能验证附带的诊断，运行期间可能有报告检查等轻量工作，不作为新的独占 CPU 性能基准。','', '|模型|种子|总均值 / P95 / 最大（ms）|','|---|---|---|']
    for r in summary:
        if r['route']!='reference':doc.append(f"|{DISPLAY[r['hand']]}|{r['route']}|{r['total_mean_ms']:.3f} / {r['total_p95_ms']:.3f} / {r['total_max_ms']:.3f}|")
    doc+=['', '## 图与产物','', '图使用相同源帧和固定 seed 7 展示三款目标，不按每款选择有利帧。median/worst 按全部三款、全部三种子的人体 MPJPE 均值排序选取。橙色是当前冻结网络，蓝色是 IK 输出；参考 IK 仍可能有残差。','', '![同一最困难源帧](same_frame_worst.png)','', '![同一中位源帧](same_frame_median.png)','', '完整逐样本文件：`work/cross_robot_custom_20261030/<hand>/`，包含输入、目标几何、三个种子人体输出、FK 参考、机器人全/主动关节、求解状态、失败、耗时、源主体与序列帧号及哈希。`results/` 保存紧凑报告、配置与核验记录。','', '## 对原设想的回答','', '- 自动生成 Custom：已验证，但需明确语义映射；部分机器人还需虚拟标记。','- 同一个 IK 算法：三款均使用原 hybrid 目标与求解参数，新增通用 URDF 适配支持 fixed 关节；原 LinkerHand FK/雅可比一致性对照通过。','- 原权重直接运行：可以，无任何重训。','- 原权重直接保持准确映射：本轮不支持。','- 任意 URDF 可用：不能据此推断；SVH 原模型自身的限位矛盾已经说明需要先审计模型。','- 原论文未见人体→已知目标结论不被替换；跨机器人免重训是更强的新设置。','']
    (RESULTS/'REPORT.md').write_text('\n'.join(doc))
    # Same source frame selection, fixed seed, identical camera and metric axes within each figure.
    scores=np.mean([np.linalg.norm(h[f'prediction_seed{s}_m']-h['reference_m'],axis=-1).mean(1) for h,_,_,_,_ in bank.values() for s in SEEDS],axis=0)
    order=np.argsort(scores)
    for tag,row in [('median',int(order[len(order)//2])),('worst',int(order[-1]))]:
        fig=plt.figure(figsize=(12,13),constrained_layout=True);axes=[]
        for k,(n,(h,g,rm,hm,a)) in enumerate(bank.items()):
            z=np.load(OUT/n/'robot_7.npz');o=np.load(OUT/n/'robot_reference.npz')
            groups=[[(h['reference_m'][row],'#303030','-','Custom reference'),(h['prediction_seed7_m'][row],'#D55E00','--','Frozen network')],[(h['reference_m'][row],'#303030','-','Custom reference'),(z['prediction_robot_m'][row]@g['human_to_robot'],'#0072B2','--','Robot from network'),(o['prediction_robot_m'][row]@g['human_to_robot'],'#009E73',':','Robot from reference')]]
            for col,traces in enumerate(groups):
                ax=fig.add_subplot(3,2,2*k+col+1,projection='3d');axes.append(ax)
                for points,color,style,label in traces:
                    q=points*1000
                    for j in range(1,16):ax.plot(q[[P[j],j],0],q[[P[j],j],1],q[[P[j],j],2],color=color,ls=style,lw=1.5)
                    ax.scatter(q[:,0],q[:,1],q[:,2],color=color,s=8,label=label)
                allp=np.concatenate([v[0] for v in traces])*1000;center=(allp.min(0)+allp.max(0))/2;r=max(np.ptp(allp,axis=0).max()/2,20)*1.12
                ax.set(xlim=(center[0]-r,center[0]+r),ylim=(center[1]-r,center[1]+r),zlim=(center[2]-r,center[2]+r),xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)');ax.set_box_aspect((1,1,1));ax.view_init(elev=22,azim=-60);ax.set_title(DISPLAY[n]+(' | Human mapping' if col==0 else ' | Robot realization'));ax.legend(fontsize=7,loc='upper left')
        limits=np.array([[*ax.get_xlim(),*ax.get_ylim(),*ax.get_zlim()] for ax in axes]);lo=limits[:,[0,2,4]].min(0);hi=limits[:,[1,3,5]].max(0);center=(lo+hi)/2;radius=(hi-lo).max()/2
        from matplotlib.ticker import MaxNLocator
        for ax in axes:
            ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius))
            for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.set_major_locator(MaxNLocator(4))
        fig.suptitle(f"Same source: {bank['inspire'][0]['source_ids'][row]} | seed 7 | {tag} aggregate frame",fontsize=12)
        fig.savefig(RESULTS/f'same_frame_{tag}.png',dpi=180);fig.savefig(RESULTS/f'same_frame_{tag}.pdf');plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
