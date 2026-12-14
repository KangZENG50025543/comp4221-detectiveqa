"""Chinese results text, calculated from validated decisions only. Never creates a judgment."""
from pathlib import Path
from study_transport import ensure
from assisted_allocation import FIELDS

LABELS=dict(zip(FIELDS,['答案有依据','理由有依据','引用能支撑结论','题目本身有疑点','答案与理由自洽']))
ORDER=('neither','first_only','second_only','both_same','both_different')

def labels(v):return ' | '.join(str(v[k]) for k in ORDER)

def rate(n,t):return f'{n}/{t}（{100*n/t:.1f}%）' if t else '暂无配对'

def section(title,pairs):
    n=pairs['paired'];v=pairs['agreement']
    ensure(n==v['paired'] and sum(pairs['joint'].values())==n,'Unequal denominators')
    result=['## '+title,'',f'有 {n} 条有效配对，五项都相同的有 {rate(v["all_agree"],n)}。','',
         '| 判断 | 都没改 | 只有人改 | 只有 AI 改 | 都改成相同结果 | 都改了但结果不同 | 最终相同 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for k in ('joint',*FIELDS):
        item=pairs['joint'] if k=='joint' else pairs['by_field'][k]
        count=v['all_agree'] if k=='joint' else v['by_field'][k]['agree']
        ensure(count==item['neither']+item['both_same'] and sum(item.values())==n,'Change table inconsistency')
        result.append(f'| {LABELS.get(k,"整条回答")} | {labels(item)} | {count} |')
    return result+['']

def build(data,originals):
    h=data['human'];r=data['received']
    ensure(h is not None and r['confirmed']>0,'No human confirmation available')
    label='已收齐' if r['complete'] else '部分回收，不能当作最终结果'
    out=['# 组内复核结果 · '+label,'',
        f'共 {r["confirmed"]}/72 次确认，其中主复核 {r["primary"]}/60 次，额外交叉复核 {r["extra"]}/12 次。做满 24 条的编号有 {r["slots_complete"]}/3 个。','',
        '同一份初评分别交给组员和 AI。改动按五项判断计算，单独写备注不算改分。以下结果按指定主复核人计数。交叉复核只用于最后一节。','',
        '组员看过初评，可能受到提示影响。双方意见一致不能证明答案正确，分数改得多也不能证明纠正得好。','']
    for title,k in [('全批主复核与本地 Qwen','all_available_first_human_second_local'),
                    ('预选 20 条与 DeepSeek Pro','shared_start_first_human_second_AI'),
                    ('相同的 Pro 有效子集与本地 Qwen','local_on_Pro_subset_first_human_second_local')]:
        out.extend(section(title,h[k]))
    out+=['## 没看过初评的独立 AI 对照','']
    ind=h['primary_vs_independent']
    out+=[f'主复核与不看初评的 Pro 判断五项完全一致的有 {rate(ind["all_agree"],ind["paired"])}。两边见到的提示不同，这一组分开报告。','',
          '## 共同材料上的一致情况','',
          '| 判断 | 三人都确认的条目 | 三个人选得相同 |','|---|---:|---:|']
    for k in FIELDS:
        triple=h['extra_check_descriptive'][k]
        out.append(f'| {LABELS[k]} | {triple["complete_triples"]} | {triple.get("n_unanimous","—")} |')
    out+=['','共同题最多六条，三个人都看过相同的初评。这里不把额外确认当成新题，也不把三个人的一致程度外推到所有回答。','',
          '## 回收检查','','| 编号 | 已确认 | 有备注的确认 |','|---|---:|---:|']
    for slot in ('R1','R2','R3'):
        confirmed=[v for v in originals.get(slot,{}).get('records',{}).values() if v['confirmed']]
        out.append(f'| {slot} | {len(confirmed)} | {sum(bool(v["note"].strip()) for v in confirmed)} |')
    out+=['','备注原文只保存在组内文件。请核对有分歧的引用和对应材料，记录真正改动的原因。复核对象是回答的证据支持程度，题库答案与主实验成绩保持不变。','']
    return '\n'.join(out)

def save(folder,data,originals):
    path=folder/'组内复核对照.md'
    raw=build(data,originals).encode('utf8')
    if path.exists():ensure(path.read_bytes()==raw,'Different existing summary')
    else:path.write_bytes(raw)
    return path
