"""Generate and validate private Markdown reviews of the locked packet."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
from pathlib import Path
import re
from zipfile import ZipFile,ZIP_DEFLATED
from build_fast_review import packet,SLOTS
from assisted_allocation import ROOT,FIELDS
from study_transport import ensure

DIRECTORY=ROOT/'output/COMP4221_Assisted_Review_MD'
ZIP=DIRECTORY.with_suffix('.zip')
GRADES=('full','partial','none','unclear')
OPTIONS=(GRADES,GRADES+('not_applicable',),GRADES,('no','yes','unclear'),('consistent','inconsistent','unclear'))
LABELS=('答案有依据吗','理由有依据吗','引用能证明结论吗','题目本身有疑点吗','答案和理由自洽吗')
NAMES={'full':'充分','partial':'部分','none':'不支持','unclear':'难判断','not_applicable':'不适用',
       'no':'未见','yes':'有','consistent':'自洽','inconsistent':'矛盾'}
CONFIRM='- [ ] 五项都同意'
MARK=re.compile(r'\[\s*([xXｘＸ√✓✔✅☑]?)\s*\]')
STEM=re.compile(r'^#\s*(R[123])\s*·\s*证据复核\s*$')

def escape(text):
    return re.sub(r'([\\\x60*_\[\]<>|~])',r'\\\1',text)

def layout(payload,slot):
    """Pairs of visible lines and locations where a choice can be recorded."""
    ids=payload['orders'][slot]
    ensure(len(ids)==len(set(ids))==24,'分工与 24 条版本不匹配')
    yield f'# {slot} · 证据复核',None
    yield '',None
    yield '每条只做一种标记。在方括号里填一个 **x**，保存后交回这份文件。',None
    yield '',None
    yield '- **五项都同意**　只勾该条的「五项都同意」。',None
    yield '- **有不同意见**　只勾表里要改成的选项，每行最多一项。没改的沿用初评。',None
    yield '- **整条留空**　算未复核。不要同时勾同意和修改。',None
    yield '',None
    yield '判断答案和理由时看全部材料。判断引用时只看实际摘录。点「查看原文」可跳到文末。',None
    yield '',None
    yield '前 20 条为主复核，最后 4 条为交叉复核。只看当次材料，不查答案。仅限组内使用。',None
    yield '',None
    for start in (1,13):
        yield ' · '.join(f'[{i:02}](#第{i:02}条)' for i in range(start,start+12)),None
        yield '',None
    for i,k in enumerate(ids,1):
        a=payload['cards'][k];r=a['response'];z=a['draft']
        ensure(not r['abstain'] and r['answer'] in a['options'] and r['citations'],'需要单独处理拒答或无引用的条目')
        yield '---',None
        yield '',None
        yield f'## 第{i:02}条',None
        yield '',None
        yield '**'+escape(a['question'])+'**',None
        yield '',None
        yield '　 '.join(f'{key}. {escape(a["options"][key])}' for key in 'ABCD'),None
        yield '',None
        yield f'**模型选 {r["answer"]}**　'+escape(r['brief_reason']),None
        yield '',None
        for j,c in enumerate(r['citations']):
            if j:yield '>',None
            yield f'> 第 {c["pid"]} 段　'+escape(c['quote']),None
        yield '',None
        yield '**初评依据**　'+escape(z['note']),None
        yield '',None
        yield '**重点核对**　'+escape(z['check']),None
        yield '',None
        nav=f'[查看原文](#原文{i:02})'
        if i<24:nav+=f'　[下一条](#第{i+1:02}条)'
        yield nav,None
        yield '',None
        yield CONFIRM,(k,i,None,('accept',))
        yield '',None
        yield '| 判断 | AI 初评 | 只勾要改成的选项 |',None
        yield '| --- | --- | --- |',None
        for field,title,choices in zip(FIELDS,LABELS,OPTIONS,strict=True):
            ensure(z[field] in choices,'本条初评不在选项范围内')
            alt=tuple(v for v in choices if v!=z[field])
            marks='　'.join('[ ] '+NAMES[v] for v in alt)
            yield f'| {title} | **{NAMES[z[field]]}** | {marks} |',(k,i,field,alt)
        yield '',None
    yield '---',None
    yield '',None
    yield '# 原文备查',None
    yield '',None
    yield '以下是每条回答当时能看到的全部片段。不同片段之间可能有省略。这里不用填。',None
    yield '',None
    for i,k in enumerate(ids,1):
        yield f'## 原文{i:02}',None
        yield '',None
        ref=f'[返回第 {i:02} 条](#第{i:02}条)'
        yield ref,None
        yield '',None
        for j,chunk in enumerate(payload['cards'][k]['evidence'],1):
            yield f'**片段 {j}**',None
            yield '',None
            for v in chunk:
                yield f'〔{v["pid"]}〕{escape(v["text"])}',None
                yield '',None
        yield ref,None
        yield '',None
    yield '复核批次　'+payload['batch'][:16]+'　'+slot,None

def document(payload,slot):
    return '\n'.join(s for s,_ in layout(payload,slot))+'\n'

def compact(s):
    t=''.join(s.split())
    if re.fullmatch(r'\|:?-+:?\|:?-+:?\|:?-+:?\|',t):return '|---|---|---|'
    return t

def parse_markdown(raw,payload,saved_utc):
    actual=[v.strip() for v in raw.lstrip('\ufeff').splitlines() if v.strip()]
    m=STEM.fullmatch(actual[0]) if actual else None
    ensure(m,'文件标题无效，请使用分配的 R1、R2 或 R3 复核表。')
    slot=m.group(1)
    expected=[(v,edit) for v,edit in layout(payload,slot) if v.strip()]
    ensure(len(actual)==len(expected),slot+' 文件缺行或有额外行。只修改方括号里的标记。')
    decisions={}
    area='说明'
    for line,(template,edit) in zip(actual,expected,strict=True):
        if template.startswith('## '):area=template[3:]
        if not edit:
            ensure(compact(line)==compact(template),f'{slot} {area} 的固定内容发生变化，请检查原文件。')
            continue
        key,i,field,alts=edit
        label=f'{slot} 第{i:02}条'
        if field is None:line=re.sub(r'^[+*]\s+(?=\[)','- ',line)
        marks=MARK.findall(line)
        ensure(len(marks)==len(alts) and compact(MARK.sub('[ ]',line))==compact(template),
               label+' 的选项或标记无法识别。请只在方括号里填写 x。')
        picked=[v for v,flag in zip(alts,marks,strict=True) if flag]
        ensure(len(picked)<=1,label+' 同一行选了多项。')
        if not picked:continue
        values=decisions.setdefault(key,{})
        ensure((field is None and not values) or (field is not None and None not in values),
               label+' 同时勾了全部同意和修改，请保留一种。')
        values[field]=picked[0]
    records={}
    for k,edits in decisions.items():
        initial=payload['cards'][k]['draft']
        values={f:edits.get(f,initial[f]) for f in FIELDS}
        records[k]={'confirmed':True,'values':values,'note':'','pid':'','quote':''}
    return {'format':'detectiveqa-individual-v1','batch':payload['batch'],'mode':payload['mode'],
            'version':payload['version'],'stage':'support','reviewer':slot,'records':records,'saved_utc':saved_utc}

def load_markdown(path,payload):
    # File last-write timestamp, not an asserted human action time.
    stamp=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat().replace('+00:00','Z')
    return parse_markdown(path.read_text(encoding='utf-8-sig'),payload,stamp)

def build(payload,dest=DIRECTORY,archive=ZIP):
    contents={s+'.md':document(payload,s).encode('utf8') for s in SLOTS}
    for name,b in contents.items():
        target=dest/name
        ensure(not target.exists() or target.read_bytes()==b,
               '发现已编辑或不同版本的复核表，已停止以免覆盖 '+str(target))
    if archive.exists():
        with ZipFile(archive) as z:
            ensure(sorted(z.namelist())==sorted(contents) and all(z.read(k)==v for k,v in contents.items()),
                   '已有同名压缩包内容不同，已停止以免覆盖。')
    dest.mkdir(parents=True,exist_ok=True)
    for name,b in contents.items():
        target=dest/name
        if not target.exists():
            with target.open('xb') as w:w.write(b)
        obj=load_markdown(target,payload)
        ensure(not obj['records'],'发放版不能存在已选项。')
    if not archive.exists():
        with ZipFile(archive,'x',compression=ZIP_DEFLATED,compresslevel=9) as z:
            for k,v in contents.items():z.writestr(k,v)
    with ZipFile(archive) as z:
        ensure(z.testzip() is None and all(z.read(k)==v for k,v in contents.items()),'压缩包内容异常。')
    return archive

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('files',nargs='*',type=Path,help='Check marked files or generate fresh copies if no paths are supplied.')
    args=ap.parse_args()
    p,links,_=packet()
    if not args.files:
        path=build(p)
        print('三份 Markdown 已生成，每人 24 条。',path)
        return
    from import_study_reviews import checked_export
    for f in args.files:
        obj=load_markdown(f,p)
        votes,_=checked_export(obj,p,links)
        slot=obj['reviewer']
        pending=[str(j) for j,k in enumerate(p['orders'][slot],1) if k not in obj['records']]
        print(slot,len(votes),'/ 24','未勾选 '+', '.join(pending) if pending else '已完成')

if __name__=='__main__':main()
