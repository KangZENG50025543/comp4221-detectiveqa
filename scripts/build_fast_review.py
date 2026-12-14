"""Build the new offline team packet. The original blank review UI remains unchanged."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
from assisted_revision import get
from assisted_allocation import BASE,ROOT,FIELDS
from study_packets import PAGE,card_key,safe_json,SLOTS
from study_transport import ensure,sha,hash_obj,read,write

OUT=ROOT/'output/agent_review'
HTML='01_assisted.html'
GUIDE='00_说明.txt'
ZIP=ROOT/'output/COMP4221_Assisted_Review.zip'

def packet():
    plan,source,drafts,_,_=get()
    cards={};links={}
    alias={r:card_key('team','support',r) for r in source}
    for r,entry in source.items():
        k=alias[r]
        cards[k]={f:entry[f] for f in ('question','options','evidence','response')}
        cards[k]['draft']={f:drafts[r][f] for f in FIELDS+('note','check')}
        links[k]={'kind':'support','source':r}
    orders={s:[alias[r] for r in plan['order'][s]] for s in SLOTS}
    ensure(len(cards)==len(links)==60 and all(len(set(v))==len(v)==24 for v in orders.values()),'Assignment mismatch')
    data={'mode':'team','version':1,'n':24,'orders':orders,'cards':cards,'fields':list(FIELDS)}
    return {**data,'batch':hash_obj(data)},links,plan

def page_template():
    text=PAGE.read_text(encoding='utf8')
    def change(a,b):
        nonlocal text
        ensure(text.count(a)==1,'UI template changed '+a[:32])
        text=text.replace(a,b)
    def section(a,b,replacement):
        change(text[text.index(a):text.index(b,text.index(a))],replacement)
    change('<title>证据复核','<title>24 条辅助复核')
    change('独立证据复核','复核 AI 的证据判断')
    change('三人各用不同编号。每次继续时选回同一个编号。无需填写姓名或学号。','按组内分工选择 R1、R2 或 R3。换设备时仍选原编号，载入自己的进度。')
    change('AI 初评 · 请自己核对','AI 初评 · 请回原文核对')
    change("P.mode==='assisted'","P.mode==='team'")
    section("$('welcome').textContent=", "const ol=create", """$('welcome').textContent='复核 AI 的证据判断';
const tips=[
 ['每人 24 条，已填好初评','前 20 条每题一份，最后 4 条用于交叉核对。同题再次出现时，只看本次材料。'],
 ['点引用，核对原文','看原文能不能支持回答和解释，再看引用本身够不够。五项都同意就直接确认，有分歧只改对应项。'],
 ['确认后才计入','难以确定可以选「难判断」。独自完成，不对照答案或他人判断。导出 24 条的 JSON 给组内汇总。']
];
""")
    change("if(!Object.hasOwn(P.cards,id))throw Error('文件中有未知题目。');",
           """if(!Object.hasOwn(P.cards,id)||!P.orders[slot].includes(id))throw Error('这条记录不属于所选编号。');
  if(!r||Object.keys(r).sort().join(',')!=='confirmed,note,pid,quote,values'||r.pid!==''||r.quote!=='')throw Error('辅助复核记录格式不对。');""")
    change("const x=JSON.parse(raw);","""const x=JSON.parse(raw);
 if(!x||Object.keys(x).sort().join(',')!=='batch,format,mode,records,reviewer,saved_utc,stage,version'||!x.saved_utc?.endsWith('Z')||!Number.isFinite(Date.parse(x.saved_utc)))throw Error('文件格式不对。');""")
    change("if(item.draft)$('draftnote').textContent=item.draft.note+'\\n'+item.draft.check;",
           "if(item.draft)$('draftnote').textContent=item.draft.note+'\\n重点核对 · '+item.draft.check;")
    change("box.append(options);return box;", """box.append(options);
 if(item.draft&&row.values[k]!==item.draft[k]){
   const restore=btn('初评为「'+names[item.draft[k]]+'」 · 恢复',()=>choose(k,item.draft[k]),'restore');
   box.append(restore);
 }
 return box;""")
    change('<div id="bottom">','<div id="bottom"><nav id="summary" aria-label="当前五项判断"></nav>')
    change('</style>',""".restore{font-size:12px;padding:4px 9px;margin-top:5px;color:#7c401e;border-color:#e5c79b;background:#fff8ec}
#draftnote{margin:0;line-height:1.58}#draft h3{margin-bottom:4px}
#summary{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:4px;margin-bottom:6px}
#summary button{font-size:12px;line-height:1.48;padding:3px 1px;color:#294b44;background:#f3f8f6;border:1px solid #d9e7e1;white-space:normal}
#summary button strong{display:block;color:#07584d;font-size:13px}#summary button.edited{background:#fff5e7;border-color:#edcea0}
#message{line-height:1.5}#confirm{min-width:146px}
@media(max-width:780px){#bottom{position:static}.field,.fragment,#toolbar{scroll-margin-top:125px}#right{padding-bottom:6px}}
@media(max-width:440px){#confirm{min-width:115px;font-size:13px;padding:9px 6px}#bottom .row{gap:5px}#prev,#skip{padding:7px 8px}}
</style>""")
    section("$('overline').textContent=","$('prev').disabled=", """$('overline').textContent=index<20?'主复核   '+(index+1)+' / 20':'交叉复核   '+(index-19)+' / 4';
 """)
    section("$('confirm').textContent=","$('message').className=", """const short=['答案','理由','引用','题目疑点','自洽性'];
 $('summary').replaceChildren();
 P.fields.forEach((k,i)=>{
   const b=btn(short[i],()=>document.querySelector('[data-field="'+k+'"]').scrollIntoView({block:'center',behavior:'smooth'}),item.draft[k]===row.values[k]?'':'edited');
   b.append(create('strong','',names[row.values[k]]||'待选择'));
   b.title='跳转到'+short[i]+'的判断';$('summary').append(b);
 });
 const edits=P.fields.filter(k=>row.values[k]!==item.draft[k]).length;
 $('confirm').textContent=done===order.length?'完成与导出':row.confirmed?'继续 →':edits?'确认修改并继续 →':'确认初评并继续 →';
 const missing=problem(item,row);
 $('message').textContent=row.confirmed?'已记录。修改后请重新确认。':(missing||(edits?'已改 '+edits+' 项，确认后才计入。':'五项沿用 AI 初评，核对后请确认。'));
 """)
    change("(label?'核查 ':'回答 ')+(j+1)","(j<20?'主复核 '+(j+1):'交叉 '+(j-19))")
    section("$('finishTitle').textContent=", "if(!$('finish').open)", """$('finishTitle').textContent=slot+' 的 24 条都已确认';
 $('finishMsg').textContent='请导出 JSON，把最后一份文件发给组内汇总。只有本次确认的判断与个人备注会进入导出文件。';
 $('beginLabels').hidden=true;
 """)
    change('<button id="beginLabels">锁定前 60 条，进入附加核查</button>','<button id="beginLabels" hidden></button>')
    section("$('beginLabels').onclick=", "$('back').onclick=", "")
    change('前 60 条判断不可更改。','不能覆盖此前锁定的判断。')
    return text

def build():
    payload,links,d=packet()
    text=page_template().replace('@@PACKET@@',safe_json(payload))
    ensure('@@PACKET@@' not in text and not any(v['source'] in text or v['qid'] in text or v['pro_id'] in text
           for v in d['keys'].values()),'Source or judgment key disclosed')
    OUT.mkdir(parents=True,exist_ok=True)
    page=OUT/HTML
    page.write_text(text,encoding='utf8',newline='\n')
    guide=OUT/GUIDE
    guide.write_text("""COMP 4221   |   证据复核   |   组内使用
请先解压，使用 Edge 或 Chrome 打开 01_assisted.html。请勿向组外转发小说片段。

1. 选自己的编号，组内分配的三个人各用不同编号。每人只做 24 条。
前 20 条各负责一道题的一份回答。后 4 条用来互相核对，遇到相同题干仍然只看本次材料。
2. 先读题和回答，点引用可跳回原段。五项已有 AI 建议，没改也要自己按确认才计入。
请分清两件事。材料可能支持答案，但回答引用的那一句不一定够。没找到证据也不等于题目出错。
3. 同意就确认，有问题只改对应项。确实看不出来，可以选「难判断」。备注可选。
不要查标准答案、别人的分数或纯 AI 对照结果。初评有误时请按你自己的判断改。
4. 右上角可随时导出个人 JSON。浏览器本地保存可能丢失，换电脑或关闭前请导出。
重新打开后选择原编号，必要时载入自己的 JSON。做完后把显示 24 条的最终 JSON 在组内交给汇总人。

这是 AI 辅助复核。旧的空白 60 条和开发集 80 条都不在这次任务里。请不要混交。
如果已看过其他组判断或做过空白版，请向汇总人说明，以便如实记录。
""",encoding='utf-8-sig')
    with ZipFile(ZIP,'w',compression=ZIP_DEFLATED,compresslevel=9) as z:
        for p in (guide,page):z.write(p,p.name)
    with ZipFile(ZIP) as z:
        ensure(z.testzip() is None and set(z.namelist())=={HTML,GUIDE} and z.read(HTML)==page.read_bytes(),'Archive mismatch')
    print('Offline packet',payload['batch'],ZIP.name,ZIP.stat().st_size)

if __name__=='__main__':build()
