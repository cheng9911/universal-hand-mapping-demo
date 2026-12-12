"""Generate auditable tables, shared-frame figures and an explicitly partial/full report."""
import runtime
from human_model import *
from common import dump,sha,FINGERS
import csv,json,datetime,shutil

CODE=Path(__file__).parent
DEST=CODE/'results'
METHODS=[f'{m}_seed{s}' for m in ['ours','s2h'] for s in [7,17,27]]+['dex_vector_A','dex_vector_B']


def write_table(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def collect():
    DEST.mkdir(exist_ok=True);work=runtime.WORK;out={};missing=[]
    for collection in ['main','self_diagnostic','custom','seen_cross_sequence']:
        p=work/'analysis'/collection/'summary.json'
        if not p.exists():missing.append(str(p.relative_to(work)));continue
        data=json.loads(p.read_text());out[collection]=data['methods'];rows=[];matrix=[];fingers=[];bins=[]
        for name in METHODS:
            if name not in data['methods']:missing.append(f'{collection}/{name}');continue
            d=data['methods'][name]
            for scope,k in [('micro','micro'),('macro','macro_equal_source_target_pairs')]:
                rows.append(dict(method=name,scope=scope,**{a:b for a,b in d[k].items() if not isinstance(b,dict)}))
            for cell,value in d['source_target'].items():matrix.append(dict(method=name,source_target=cell,**{a:b for a,b in value.items() if not isinstance(b,dict)}))
            for finger in FINGERS:fingers.append(dict(method=name,finger=finger,mpjpe_mm=d['micro'][f'{finger}_mpjpe_mm']))
            for interval,value in d['morphology_bins'].items():bins.append(dict(method=name,morphology_difference_bin=interval,**{a:b for a,b in value.items() if not isinstance(b,dict)}))
        for suffix,table in [('metrics',rows),('source_target',matrix),('fingers',fingers),('morphology',bins)]:write_table(DEST/f'{collection}_{suffix}.csv',table)
        shutil.copy2(p,DEST/f'{collection}_summary.json')
        shutil.copy2(p.parent/'same_sample_hard_cases.csv',DEST/f'{collection}_hard_cases.csv')
    for name,relative,expected in [('control','control/summary.json',METHODS),('robot','robot_outputs/summary.json',[m for m in METHODS if not m.startswith('dex')]+['direct_dex_vector_A','direct_dex_vector_B','reference_custom','dex_vector_A','dex_vector_B'])]:
        p=work/relative
        if not p.exists():missing.append(relative);continue
        d=json.loads(p.read_text())['methods'];out[name]=d
        for m in expected:
            if m not in d:missing.append(f'{name}/{m}')
        if name=='control':
            write_table(DEST/'control_summary.csv',[dict(method=m,**{k:v for k,v in r.items() if k!='cells'}) for m,r in d.items()])
            write_table(DEST/'control_cells.csv',[dict(method=m,**cell) for m,r in d.items() for cell in r['cells']])
        else:
            table=[]
            for m,groups in d.items():
                table.extend(dict(method=m,scope=k,**v) for k,v in groups.items())
                cells=[v for k,v in groups.items() if k!='micro']
                macro={k:float(np.mean([v[k] for v in cells])) for k in ['end_to_end_coordinate_rmse_mm','human_error_mpjpe_mm','backend_tracking_mm','end_to_end_mpjpe_mm'] if all(v[k] is not None for v in cells)}
                macro['failure_rate']=float(np.mean([v['failed_n']/v['n'] for v in cells]));table.append(dict(method=m,scope='macro_equal_source_subjects',**macro))
            write_table(DEST/'robot_metrics.csv',table)
        shutil.copy2(p,DEST/f'{name}_summary.json')
    for collection in ['main','robot']:
        p=work/f'latency/{collection}.json'
        if p.exists():
            out[f'latency_{collection}']=json.loads(p.read_text());shutil.copy2(p,DEST/f'latency_{collection}.json')
            write_table(DEST/f'latency_{collection}.csv',[dict(method=m,stage=k,**v) for m,r in out[f'latency_{collection}']['methods'].items() for k,v in r.items()])
        else:missing.append(f'latency/{collection}.json')
    return out,missing


def figures(data):
    import matplotlib
    matplotlib.use('Agg')
    # System site startup preloads an older mpl_toolkits namespace. Use the
    # toolkit bundled with the selected matplotlib; no environment mutation.
    import mpl_toolkits
    mpl_toolkits.__path__=[str(Path(matplotlib.__file__).parent.parent/'mpl_toolkits')]
    import matplotlib.pyplot as plt
    methods=data.get('main',{})
    if not methods:return
    # Representative seed is fixed7, never chosen using test performance.
    names=[n for n in ['ours_seed7','dex_vector_A','dex_vector_B','s2h_seed7'] if n in methods]
    labels={'ours_seed7':'Ours (seed7)','dex_vector_A':'Vector A','dex_vector_B':'Vector B','s2h_seed7':'S2H (seed7)'}
    subject=[10,11,24,25,26];fig,axes=plt.subplots(1,len(names),figsize=(4*len(names),4.4),squeeze=False)
    mats=[]
    for n in names:
        m=np.full((5,5),np.nan)
        for a,s in enumerate(subject):
            for b,t in enumerate(subject):
                if s!=t:m[a,b]=methods[n]['source_target'][f'{s}->{t}']['mpjpe_mm']
        mats.append(m)
    vmax=max(np.nanmax(m) for m in mats)
    for ax,n,m in zip(axes[0],names,mats):
        im=ax.imshow(m,vmin=0,vmax=vmax,cmap='viridis');ax.set_title(labels[n]);ax.set_xticks(range(5),subject);ax.set_yticks(range(5),subject);ax.set_xlabel('Target subject');ax.set_ylabel('Source subject')
        for a in range(5):
            for b in range(5):
                if np.isfinite(m[a,b]):ax.text(b,a,f'{m[a,b]:.2f}',ha='center',va='center',color='white' if m[a,b]<vmax*.6 else 'black',fontsize=9)
    fig.colorbar(im,ax=axes[0].tolist(),label='MPJPE (mm)',shrink=.7);fig.suptitle('Same-pose FK agreement; '+('S2H training pending' if 's2h_seed7' not in methods else 'strict unseen subjects'))
    fig.savefig(DEST/'source_target_matrix.png',dpi=180,bbox_inches='tight');fig.savefig(DEST/'source_target_matrix.pdf',bbox_inches='tight');plt.close(fig)
    arrays={n:dict(np.load(runtime.WORK/f'human_outputs/main/{n}.npz')) for n in names}
    metrics={n:dict(np.load(runtime.WORK/f'analysis/main/{n}_reference_metrics.npz')) for n in names}
    # Union of each displayed method's worst frame, no success-based selection.
    indices=sorted({int(np.argmax(metrics[n]['mpjpe_mm'])) for n in names})
    for rank,i in enumerate(indices):
        fig=plt.figure(figsize=(4.1*len(names),4.3));ref=metrics[names[0]]['reference16'][i]*1000
        allp=np.concatenate([ref]+[arrays[n]['points'][i,:16]*1000 for n in names]);lo=allp.min(0);hi=allp.max(0);center=(lo+hi)/2;radius=max((hi-lo).max()/2,1)
        for j,n in enumerate(names):
            ax=fig.add_subplot(1,len(names),j+1,projection='3d');pred=arrays[n]['points'][i,:16]*1000
            for skeleton,color,label in [(ref,'#0072B2','Reference'),(pred,'#D55E00','Prediction')]:
                for finger in range(5):
                    ids=[0]+list(range(1+3*finger,4+3*finger));p=skeleton[ids];ax.plot(*p.T,color=color,marker='o',markersize=3,label=label if finger==0 else None)
            ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius),xlabel='x (mm)',ylabel='y (mm)',zlabel='z (mm)');ax.set_box_aspect((1,1,1));ax.view_init(28,-65)
            ax.set_title(f"{labels[n]}\nMPJPE {metrics[n]['mpjpe_mm'][i]:.3f} mm");ax.legend(fontsize=8)
        a=arrays[names[0]];fig.suptitle(f"{a['source_id'][i]} -> {a['target_id'][i]} | same sample, origins16")
        fig.tight_layout();fig.savefig(DEST/f'hard_case_{rank+1}.png',dpi=160,bbox_inches='tight');plt.close(fig)


def run():
    data,missing=collect();figures(data);work=runtime.WORK
    status='完整自动测试产物已生成，仍需人工审阅结论' if not missing else '阶段结果；三方法完整验收尚未完成'
    lines=['# 未见人体形态运动映射对比实验',f'\n状态：**{status}**。生成时间：{datetime.datetime.now().isoformat(timespec="seconds")}。',
        '\n正式方法为共享运动表示、官方 dex-retargeting Vector、Semantics2Hands；DexPilot 按用户决定暂停。A/B 是 Vector 两种缩放设置，不是两篇论文。',
        '\n## 研究口径',
        '主实验固定 5 个未见源主体的 4,053 帧，各映射到另 4 个未见目标，共16,212对。训练21主体12,025帧，验证主体9共1,796帧。488帧已见主体跨序列诊断映射到5个未见目标，共2,440对，单列。测试形态和动作不参与训练或参数选择。',
        '参考为同姿态目标人体FK。输入是由MANO标注离线生成的理想21点，不是原始传感器跟踪；原始姿态不向在线算法提供。本文结果反映运动对应参考的符合程度，不检验抓握、接触或碰撞。',
        '几何信息对各方法共同可用。我们的方法读取16个原点和目标骨长；Vector读取腕—5个真实网格指尖向量；S2H通过共同21点拟合器获得旋转，并保留原生局部语义。完整人体活动域采用SO(3)，不是生理限位。',
        '\n## 主实验结果',
        '| 方法 | 逐坐标RMSE/mm | MPJPE/mm | macro RMSE/mm | 骨长MAE/mm | 失败/总数 |',
        '|---|---:|---:|---:|---:|---:|']
    for n,r in data.get('main',{}).items():
        m=r['micro'];lines.append(f"| {n} | {m['coordinate_rmse_mm']:.4f} | {m['mpjpe_mm']:.4f} | {r['macro_equal_source_target_pairs']['coordinate_rmse_mm']:.4f} | {m['bone_length_mae_mm']:.4f} | {m['failed_n']}/{m['n']} |")
    lines+=['\n同一形态对内的帧具有相关性。macro为20个源×目标格子的等权均值；三个随机种子不当作额外人体主体。这里不使用逐帧显著性检验夸大统计证据。',
        '![源目标矩阵](source_target_matrix.png)',
        '\n## 收益与边界',
        '共享表示的训练监督与本轮同姿态FK参考一致，而Vector原目标保持腕—指尖向量，S2H原目标保持局部语义及重建。因此FK误差低不能单独证明对其他任务更优；原目标值/语义余弦同时保留在逐样本文件中。',
        'Vector经FK输出严格满足给定骨长；我们的直接坐标解码存在骨长偏差，也不输出完整MANO姿态。该局限必须与精度收益一起报告。',
        'Custom是已知目标设置：我们的方法训练时包含Custom目标；S2H采用原生骨架头，仅从其已训练域向Custom几何迁移。双方目标曝光不同，综合评估不替代严格未见目标主实验。',
        'S2H额外使用经用户批准的作者Mixamo训练角色Aj/BigVegas/Kaya，验证角色SportyGranny；MANO域只用冻结主体。它与我们的方法训练数据和目标不同，不把该对照解释成只改变网络结构的消融。',
        '\n## 同一运动、不同源形态控制',
        '| 方法 | 参考RMSE/mm | 跨源形态一致性RMS/mm | 失败数 |', '|---|---:|---:|---:|']
    for n,r in data.get('control',{}).items():lines.append(f"| {n} | {r['coordinate_rmse_mm']:.4f} | {r['mean_consistency_coordinate_rms_mm']:.4f} | {r['failed_n']} |")
    lines+=['\n控制实验200个运动×5个合成源形态×5个目标，共5,000对；不是增加了真实采集主体。独立姿态逐样本重置状态，必须同时读参考误差和一致性。',
        '\n## 机器人综合评估',
        '| 路线 | 端到端坐标RMSE/mm | 人体MPJPE/mm | 后端实际输入跟踪/mm | 未收敛数 | 最大限位偏差/rad |',
        '|---|---:|---:|---:|---:|---:|']
    for n,r in data.get('robot',{}).items():
        m=r['micro'];h='不适用' if m['human_error_mpjpe_mm'] is None else f"{m['human_error_mpjpe_mm']:.4f}"
        lines.append(f"| {n} | {m['end_to_end_coordinate_rmse_mm']:.4f} | {h} | {m['backend_tracking_mm']:.4f} | {m['failed_n']} | {m['max_full_limit_violation_rad']:.7f} |")
    lines+=['\n直接Vector的跟踪口径为5个缩放腕—指尖向量；经Custom的后端跟踪为16原点MPJPE，两列含义不可直接等同比较。端到端坐标RMSE统一对同一参考Custom16。不同阶段误差不能相加。',
        '参考Custom→机器人是后端诊断，不是全局可达误差下界。所有迭代上限样本保留，未收敛不等于输出无效，也不能宣称求解成功。官方Vector额外1e-3参数边界裕量原样保留，其主动/被动限位偏差如实记录。',
        '\n## 在线延迟与人工调整',
        '训练完成后的独立交错计时见latency_main.csv和latency_robot.csv。若文件未生成，现有单独运行时间受并行训练影响，不能作为最终速度结论。',
        '| 方法 | 更换操作者 | 目标设置/标定 |', '|---|---|---|',
        '| 共享表示 | 无逐人缩放调参或重新训练 | 已知目标骨长；共同坐标约定 |',
        '| 官方Vector A | 固定API scaling=1，不逐人调参 | 已知人体/机器人FK |',
        '| Vector B | 依据当前观测和目标几何自动单标量缩放，无人工逐人调优 | 腕—5指尖静态长度均值比 |',
        '| S2H | 原生尺寸归一化，无人工逐人全局缩放 | 21点旋转拟合、目标形态/TBS或骨架轴；这些步骤的误差和时间必须计入 |',
        '\n因此“无需人工缩放”并非我们方法独占的性质；本实验检验自动化条件下的实际误差、速度和形态差异。',
        '\n## 时序与数据限制',
        '真实序列及帧顺序已保留，Vector在序列边界同时重置优化器和滤波器；S2H使用末尾8帧、首帧重复填充，无未来帧。未验证capture物理时钟，不报告以秒为单位的抖动、速度跟踪或滞后改善。',
        '源形态从理想MCP几何估计；真实噪声和遮挡泛化尚未得到支持。当前5个未见主体的结论不等于任意人体形态保证。Custom指尖由末节网格几何长度沿人体末节方向扩展，明确不是原生MANO网格。',
        '\n## 交付索引',
        '主实验/Custom/同主体/已见跨序列各有metrics、source_target、fingers、morphology、hard_cases表。control_cells.csv保存控制组每个运动×目标；robot_metrics.csv含分主体和macro。hard_case_*.png逐帧比较相同样本，不挑选成功动作。',
        f'完整逐样本原始输出、旋转、实际输入、参考、耗时与状态：`{work}`。代码、复现命令与审计在本目录上一级。',
        '\n## 待完成项']
    lines.extend(['- '+m for m in missing] if missing else ['自动检查所要求的产物已齐全；论文主张仍按上面的证据边界限定。'])
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    dump(DEST/'delivery_status.json',dict(complete_artifact_set=not missing,missing=missing,generated_at=datetime.datetime.now().isoformat(),active_methods=['ours','official Vector','Semantics2Hands'],DexPilot='postponed by user'))
    # Small reproducibility records are tracked alongside code; weights/raw output stay in work.
    archive=DEST/'provenance';archive.mkdir(exist_ok=True)
    for pattern in ['*protocol.json','*freeze.json','*verification.json','upstream_integrity.json','serialization_repair.json','s2h_compatibility.patch','dependency_inventory.json']:
        for p in work.glob(pattern):shutil.copy2(p,archive/p.name)
    print(status,'missing',len(missing),flush=True)


if __name__=='__main__':run()
