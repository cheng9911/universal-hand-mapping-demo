"""Aggregate seeds without treating frames as independent human replicates."""
from common import *
import csv,platform,os,argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter

def table_rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def mean_sd(v):return f'{np.mean(v):.3f} ± {np.std(v,ddof=1):.3f}' if len(v)>1 else f'{v[0]:.3f}'

def main(skip_animation=False):
    out=OUT/'report';out.mkdir(exist_ok=True)
    ev={p.stem:json.loads(p.read_text()) for p in (OUT/'evaluation').glob('*.json')}
    pipe={p.stem:json.loads(p.read_text()) for p in (OUT/'pipeline').glob('*.json') if p.stem!='direct_baseline_definition'}
    model={p.stem:json.loads(p.read_text()) for p in (OUT/'models').glob('*.json')}
    labels={'A':'小数据（9人，8247帧）','B':'完整数据（21人，12025帧）','C':'B + 主体均衡','D':'C + 多目标/非均匀形态增强','E':'D的数据，完整骨架坐标输入'}
    lines=['# 跨人体形态统一运动映射：扩充实验','', '本实验使用同姿态 FK 教师评价跨形态运动迁移。误差是对既定教师的拟合误差，不是物理抓握精度。全部结果来自重新训练；旧的 0.344 mm 不作为比较基准。','', '## 数据与协议','', '- 本地左手拟合共 18,362 个唯一帧：train 12,025（21人）、val 1,796（主体9）、test 4,541。','- 严格未见主体：10、11、24、25、26，共4,053帧。已见主体0、1、12的488个测试帧单列。','- 原始machine/human训练标注有623个重复帧，按split/capture/frame/side去重，human优先；all不是额外独立数据。','- 小数据组保留历史8,247帧的身份范围，修正split/Capture身份映射。目标形态均值统一由对应训练主体的train拟合计算；A只使用其中9人的目标。','- 有效拟合全部保留。原始关节中不可见关节的零值独立记录；不据此丢弃有效MANO拟合。','- LEFT shapedirs按官方条件修正；姿态加入MANO均值。统一移除根旋转/平移，所有方法获得同样校准后的16点源骨架。','- 源输入来自真实动作的MANO拟合FK，未检验相机预测噪声或原始关节观测网络的鲁棒性。','- 三个种子7/17/27，每组12,000步、batch128，共1,536,000次样本呈现；隐藏层均128/128。E输入63维，其他60维，参数差异如实报告。','- 模型由subject9全量验证帧、固定5个目标的逐坐标RMSE选择；测试集不用于选模。','- D/E每个源动作多次覆盖目标；21个训练合成形态和7个留出合成形态由训练骨长范围独立采样。合成形态是MANO拓扑骨架扩展，不是新增真实主体。','- 主测试覆盖所有源帧×34个目标（21训练真实形态、5未见真实形态、7留出合成形态、1 Custom）。跨未见人与另一未见人单独排除同一主体目标。','', '## 第一阶段：重新训练与统一测试','', '表中为3个种子的均值 ± 样本标准差；误差单位mm。标准差描述训练随机性，不是人体总体置信区间。','', '|组别|未见人→另一未见人 RMSE|未见人→训练形态 RMSE|未见人→Custom RMSE|Custom MPJPE|Custom P95帧MPJPE|','|---|---:|---:|---:|---:|---:|']
    def score(g,key):return np.mean([ev[f'{g}_seed{s}']['summary'][key]['micro']['coordinate_rmse_mm'] for s in [7,17,27]])
    ah=score('A','test_unseen_to_other_unseen_person');bh=score('B','test_unseen_to_other_unseen_person');ac=score('A','test_unseen_to_custom');dc=score('D','test_unseen_to_custom')
    ar=np.mean([pipe[f'A_seed{s}']['robot_vs_custom_reference']['coordinate_rmse_mm'] for s in [7,17,27]]);dr=np.mean([pipe[f'D_seed{s}']['robot_vs_custom_reference']['coordinate_rmse_mm'] for s in [7,17,27]])
    findings=['## 主要结果','',f'完整真实数据训练将“未见人→另一未见人”的逐坐标RMSE从{ah:.3f}降至{bh:.3f} mm（下降{(1-bh/ah)*100:.1f}%）。这是修正约定后的同测试协议比较。', '',f'完整增强组D的未见人→Custom从小数据组的{ac:.3f}降至{dc:.3f} mm（下降{(1-dc/ac)*100:.1f}%）。但D在未见真实人体目标上不如B/C；均衡与增强没有带来全面提升，二者应分别讨论。Custom的MPJPE则是B优于D（0.551对0.570 mm），不能只按RMSE声称所有精度提高。', '',f'机器人端到端误差仅从{ar:.4f}变为{dr:.4f} mm；参考Custom诊断为{pipe["oracle_custom"]["robot_vs_custom_reference"]["coordinate_rmse_mm"]:.4f} mm。第一阶段改善没有转化为明显的机器人精度改善，当前主要残差来自人体运动目标与受限机器人运动学之间的差异。','', 'E完整骨架输入在本协议下整体不如D共享方向表示；这是当前教师、架构、预算的实验结果，不是对所有输入编码的普遍结论。','']
    lines[4:4]=findings
    summaryrows=[]
    for g in 'ABCDE':
        names=[f'{g}_seed{s}' for s in [7,17,27]]
        vals=[]
        for key,metric in [('test_unseen_to_other_unseen_person','coordinate_rmse_mm'),('test_unseen_to_train','coordinate_rmse_mm'),('test_unseen_to_custom','coordinate_rmse_mm'),('test_unseen_to_custom','mpjpe_mm'),('test_unseen_to_custom','p95_frame_mpjpe_mm')]:vals.append([ev[n]['summary'][key]['micro'][metric] for n in names])
        lines.append('|'+labels[g]+'|'+'|'.join(mean_sd(v) for v in vals)+'|')
        summaryrows.append(dict(group=g,human_cross_rmse_mean=np.mean(vals[0]),custom_rmse_mean=np.mean(vals[2]),custom_rmse_sd=np.std(vals[2],ddof=1),custom_mpjpe_mean=np.mean(vals[3])))
    lines+=['','所有主体、目标、手指、形态差异分组在evaluation目录的CSV；每个组同时提供micro和按源主体×目标形态平均的macro。末节关节原点指标不称为真实指尖。','', '|组别|源帧使用数|独特配对数（seed7）|每帧覆盖目标最少/最多|参数量|训练时间秒（三种子平均）|','|---|---:|---:|---:|---:|---:|']
    for g in 'ABCDE':
        m=model[f'{g}_seed7'];lines.append(f"|{g}|{m['source_frames_used']}|{m['unique_pairs']}|{m['min_targets_per_train_frame']}/{m['max_targets_per_train_frame']}|{m['parameters']}|{np.mean([model[f'{g}_seed{s}']['training_seconds'] for s in [7,17,27]]):.1f}|")
    lines+=['','## Custom 定义与第二阶段','', 'Custom使用URDF零位的腕到五个手指基座位置，以及对应骨段长度。先用掌部正交坐标架对齐URDF与训练平均人体；指内静止方向保留平均人体方向，局部旋转使用同一MANO人体FK语义。URDF机械转轴、mimic和辅助拇指关节没有进入第一阶段人体模型。它是URDF尺寸的人体运动学骨架扩展，不是原生β参数MANO网格。','', '网络输出16个坐标，直接作为第二阶段语义点输入。没有隐含的人体旋转恢复、末节真值、骨长投影或网格拟合步骤；骨长偏差仍如实报告。Custom是所有组训练时的已知目标，仅测试源主体未见，不声称Custom零样本泛化。','', '机器人优化独立主动量u，完整q=A u+b。所有主动与mimic被动限位一起求交；同一位置+骨向量目标、同样40次最大函数评估与固定初始化。零限位起点会使TRF误提前收敛，已通过独立可达目标实验定位，并统一改为零位向可行区间内部移动1%的启动点。修订保存在stage2_protocol_amendment.json，未使用测试误差调参。','', '以下为4,053个未见主体帧。机器人跟踪输入的误差与对Custom教师的端到端误差分别计算，不能相加。','', '|方法|Stage1→Custom RMSE|机器人→实际输入 RMSE|机器人→Custom参考 RMSE|未收敛帧（三种子平均）|','|---|---:|---:|---:|---:|']
    for g in ['A','D','E']:
        ns=[f'{g}_seed{s}' for s in [7,17,27]];cols=[[pipe[n][key]['coordinate_rmse_mm'] for n in ns] for key in ['input_vs_custom_reference','robot_follow_actual_input','robot_vs_custom_reference']]
        lines.append('|'+g+'|'+'|'.join(mean_sd(v) for v in cols)+f"|{np.mean([pipe[n]['nonconverged_frames'] for n in ns]):.1f} /4541全测试帧|")
    for n,title in [('oracle_custom','参考Custom诊断'),('direct_vector_fixed_scale','直接Vector固定缩放'),('direct_vector_automatic_edge_scale','直接Vector自动逐骨缩放')]:
        z=pipe[n];lines.append(f"|{title}|{z['input_vs_custom_reference']['coordinate_rmse_mm']:.3f}|{z['robot_follow_actual_input']['coordinate_rmse_mm']:.3f}|{z['robot_vs_custom_reference']['coordinate_rmse_mm']:.3f}|{z['nonconverged_frames']} /4541全测试帧|")
    lines+=['','直接基线是本仓库明确实现的Vector式几何优化，不声称复现官方dex-retargeting/DexPilot。固定比例只由train确定；自动版本使用同样可获得的源骨架骨长与目标骨长。诊断参考Custom只用于单独oracle组，未传给网络组求解器。','', '## 速度、连续性与限制','', '单帧速度使用相同CPU和OPENBLAS_NUM_THREADS=1；所有15个模型按固定随机顺序交错，先各预热200次，再各测3000次，降低顺序和CPU调频影响。第一阶段计时从已给定的腕位置/朝向开始，包含坐标变换和特征；不包括图像感知或MANO拟合。后台批量生成教师与在线解码分开。','', '|组别|第一阶段均值ms|第一阶段P95 ms|完整链路均值ms|完整链路P95 ms|','|---|---:|---:|---:|---:|']
    for g in ['A','D','E']:
        ns=[f'{g}_seed{s}' for s in [7,17,27]];lines.append('|'+g+'|'+mean_sd([ev[n]['timing']['stage1_total']['mean_ms'] for n in ns])+'|'+mean_sd([ev[n]['timing']['stage1_total']['p95_ms'] for n in ns])+'|'+mean_sd([pipe[n]['full_chain_mean_ms'] for n in ns])+'|'+mean_sd([pipe[n]['full_chain_p95_ms'] for n in ns])+'|')
    lines+=['','- 所有帧均恢复了真实序列名和帧编号，但本地没有每个capture的物理采样时钟；原始论文说明采集可能为30–90 fps。因此时间戳明确标为不可用，不编造速度误差、加速度抖动或时延结论。机器人主实验为独立帧求解；带明确dt的速度约束接口通过合成运动单测，但这不是本数据的连续控制成绩。','- 动画展示同一真实序列的帧顺序，播放速度仅供演示，不代表原始时间。','- 16点不包含真实指尖及完整末节姿态，机器人末端转动可能在这些观测下不可辨识。','- 全部比较使用同一人体FK教师。教师拟合优秀不能单独证明语义动作最优，更不能证明真实抓握成功。','- q_c去除了单段长度，但方向仍受静止骨方向及姿态影响，不能把它称为数学上完全消除人体形态的信息。','- 本轮主体均衡与训练形态扩充的有效性需看各组测试差异；D同时改变多配对与非均匀增强，不能将二者收益单独归因。','- 测试主体仅5人，且每人的动作覆盖、标注来源不同；跨主体差异不能只归因于骨长。','- 位置残差较大、限位激活和未收敛均保留。达到优化收敛不代表机器人可精确实现人体动作。','', '## 文件与复现','', '实验目录：`work/expansion/`；代码：`experiments/shared_motion_expansion/`。数据及测试清单SHA256在protocol.json；每个模型含权重哈希、验证选择步数、完整训练日志和配对计数矩阵。pipeline/*.npz记录源ID、主体、帧、源骨架、坐标变换、q_c、真实输入、u、全关节q、FK、逐模块耗时及状态。每个NPZ的同名JSON提供误差分解和失败样例。','', '复现命令见实验README.md。历史scripts/artifacts及原仓库不覆盖。','', '约定依据：[官方InterHand渲染](https://github.com/facebookresearch/InterHand2.6M/blob/main/tool/MANO_render/render.py)、[SMPL-X MANO实现](https://github.com/vchoutas/smplx/blob/main/smplx/body_models.py)、[InterHand论文采集说明](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123650545.pdf)。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    with (out/'summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(summaryrows[0]));w.writeheader();w.writerows(summaryrows)
    # Three-seed performance, and source-subject improvements on the same Custom target.
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for j,key in enumerate(['test_unseen_to_other_unseen_person','test_unseen_to_custom']):
        a=np.array([[ev[f'{g}_seed{s}']['summary'][key]['micro']['coordinate_rmse_mm'] for s in [7,17,27]] for g in 'ABCDE'])
        axs[j].bar(list('ABCDE'),a.mean(1),yerr=a.std(1,ddof=1),capsize=4,color=['#777777','#56B4E9','#009E73','#0072B2','#E69F00']);axs[j].set_ylabel('Coordinate RMSE (mm)');axs[j].set_title(['Unseen person to other unseen person','Unseen person to known Custom target'][j]);axs[j].grid(axis='y',alpha=.2)
    fig.savefig(out/'stage1_comparison.png',dpi=180);fig.savefig(out/'stage1_comparison.pdf');plt.close(fig)
    subjects=[10,11,24,25,26];matrix=[]
    for g in 'ABCDE':
        row=[]
        for sid in subjects:
            v=[]
            for seed in [7,17,27]:
                rr=table_rows(OUT/'evaluation'/f'{g}_seed{seed}_by_source_target.csv');v.extend(float(x['coordinate_rmse_mm']) for x in rr if int(x['source_subject'])==sid and x['target_group']=='custom')
            row.append(np.mean(v))
        matrix.append(row)
    matrix=np.array(matrix);fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True);im=ax.imshow(matrix,cmap='viridis');ax.set_xticks(range(5));ax.set_xticklabels(subjects);ax.set_yticks(range(5));ax.set_yticklabels(list('ABCDE'));ax.set_xlabel('Unseen source subject');ax.set_title('Custom coordinate RMSE (mm), mean of 3 seeds')
    for i in range(5):
        for j in range(5):ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]<np.median(matrix) else 'black')
    fig.colorbar(im,ax=ax);fig.savefig(out/'by_subject.png',dpi=180);plt.close(fig)
    dump(out/'subject_custom_matrix.json',dict(subjects=subjects,groups=list('ABCDE'),coordinate_rmse_mm=matrix.tolist()))
    if not skip_animation:animate(out)
    print(out/'REPORT.md',flush=True)

def animate(out):
    z=dict(np.load(OUT/'pipeline/D_seed7.npz'));valid=np.isin(z['subject'],[10,11,24,25,26]);seqs=z['sequence'];seq=max(set(seqs[valid]),key=lambda s:sum(seqs==s));idx=np.flatnonzero(seqs==seq);idx=idx[np.argsort(z['frame_index'][idx])]
    # Show a contiguous saved block chosen for source movement, not low error.
    width=min(50,len(idx));starts=range(max(1,len(idx)-width+1));start=max(starts,key=lambda k:np.linalg.norm(np.diff(z['source_canonical_m'][idx[k:k+width]],axis=0),axis=-1).sum());idx=idx[start:start+width]
    source=z['source_canonical_m']@z['custom_to_robot_rotation'].T;custom=z['actual_stage2_input_m'];robot=z['robot_points_m'];reference=z['custom_reference_m'];colors=plt.get_cmap('tab10').colors
    fig=plt.figure(figsize=(12,4));axes=[fig.add_subplot(1,3,k+1,projection='3d') for k in range(3)]
    frames=[source,custom,robot];titles=['Source human (fitted skeleton)','Predicted Custom (dashed: teacher)','URDF FK (dashed: Custom teacher)']
    def draw(k):
        i=idx[k]
        for n,ax in enumerate(axes):
            ax.clear();p=frames[n][i]*1000
            for e,(a,b) in enumerate(E):ax.plot(*p[[a,b]].T,color=colors[e//3],lw=2)
            if n:
                ref=reference[i]*1000
                for a,b in E:ax.plot(*ref[[a,b]].T,color='grey',lw=1,ls='--',alpha=.55)
            center=np.mean(frames[n][idx].reshape(-1,3),axis=0)*1000;radius=max(75,np.ptp(frames[n][idx].reshape(-1,3)*1000,axis=0).max()/2+10)
            ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius);ax.set_zlim(center[2]-radius,center[2]+radius);ax.set_box_aspect((1,1,1));ax.view_init(25,45);ax.set_title(titles[n],fontsize=10);ax.set_xlabel('x mm',fontsize=8);ax.set_ylabel('y mm',fontsize=8);ax.set_zlabel('z mm',fontsize=8,labelpad=10);ax.tick_params(labelsize=8)
        fig.suptitle(f"D seed7 | {seq} | frame {z['frame_index'][i]}\nOrdered observations; illustrative playback speed, physical timestamps unavailable",fontsize=10)
        fig.subplots_adjust(top=.76,wspace=.08)
    draw(0);fig.savefig(out/'pipeline_frame.png',dpi=150)
    animation=FuncAnimation(fig,draw,frames=len(idx),interval=250);animation.save(out/'pipeline.gif',writer=PillowWriter(fps=4),dpi=100);plt.close(fig)
    dump(out/'animation_manifest.json',dict(pipeline='D_seed7',sequence=seq,source_ids=z['source_ids'][idx].tolist(),frame_indices=z['frame_index'][idx].tolist(),selection='max-source-motion contiguous50-saved-frame window in longest unseen sequence; no error selection',playback_fps=4,physical_timestamps_available=False))
    # Worst end-to-end frame is also saved explicitly, without cherry-picking success.
    worst=int(np.argmax(np.linalg.norm(robot-reference,axis=-1).mean(1)));dump(out/'worst_frame.json',dict(source_id=str(z['source_ids'][worst]),subject=int(z['subject'][worst]),frame=int(z['frame_index'][worst]),robot_mpjpe_mm=float(np.linalg.norm(robot[worst]-reference[worst],axis=-1).mean()*1000)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--skip-animation',action='store_true');main(p.parse_args().skip_animation)
