"""Create an offline viewer. Run after inspect_data.py."""
import json
from pathlib import Path
import pandas as pd

trials = {}
for run in ("T1","T2","T3","T4"):
    frame = pd.read_csv(f"data/{run}_10min.csv", parse_dates=["end"])
    dates = (frame.end - pd.Timedelta(minutes=10)).dt.strftime("%m-%d")
    trials[run] = {date: json.loads(group.hum_upper.round(2).to_json(orient="values"))
                   for date, group in frame.groupby(dates)}

html = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>재배 주기별 상대습도</title>
<style>
body{background:#f2f5f6;color:#142e3a;font:16px/1.55 system-ui;margin:4% auto;width:min(94%,1080px)}
section{background:white;padding:20px;border-radius:12px;margin:16px 0}
h1,h2{margin:0}p{color:#435b69}b{color:#007568}svg{width:100%;display:block}
select{font:inherit;padding:4px;margin:0 6px}text{font:13px Arial;fill:#506877}
</style><small>FLORIDA · 2022　 /　 HUM_UPPER</small>
<h1>재배 주기별 상대습도</h1>
<p>10분 동안 30건 이상 측정된 구간의 평균입니다. <b>녹색 선은 상대습도(%)</b>이고 살구색은 측정이 부족한 구간입니다. 날짜는 기록 장치 기준입니다.</p>
<section><h2>하루 자세히 보기</h2><label>주기<select id="run"></select></label><label>날짜<select id="date"></select></label>
<span id="stats"></span><div id="zoom"></div></section><div id="overview"></div>
<p>각 주기 첫날과 마지막 날은 부분 관측일입니다. 그림 양 끝의 빈 구간에는 실험 시작 전과 종료 후도 포함됩니다.</p>
<a href="https://doi.org/10.17632/rmvgvkg8vn.1">Pompeo et al. · Mendeley Data v1</a>
<script>
const data=DATASET, el=id=>document.getElementById(id);
function graph(a,labels){
 let x=i=>40+936*i/a.length, y=v=>12+2.4*(90-v), path='', gaps='', grid='';
 for(let v=30;v<=90;v+=15) grid+='<path stroke="#dce6e8" d="M40 '+y(v)+'h936"/><text x="10" y="'+(y(v)+4)+'">'+v+'</text>';
 a.forEach((v,i)=>{
 if(v===null) gaps+='<rect x="'+x(i)+'" y="12" width="'+(936/a.length+.1)+'" height="156" fill="#ffe5d5"/>';
 else path+=(i&&a[i-1]!==null?'L':'M')+x(i+.5).toFixed(2)+' '+y(v).toFixed(2)+' ';
 });
 labels.forEach(([i,s])=>grid+='<text text-anchor="middle" x="'+x(i)+'" y="189">'+s+'</text>');
 return '<svg viewBox="0 0 1010 198">'+gaps+grid+'<path fill="none" stroke="#008574" stroke-width="1.35" d="'+path+'"/></svg>';
}
for(let [r,d] of Object.entries(data)){
 el('run').add(new Option(r,r));
 let a=Object.values(d).flat(), labels=Object.keys(d).map((s,i)=>[144*i,s]).filter((_,i)=>i%5===0||i===34);
 el('overview').innerHTML+='<section><b>'+r+'　·　유효 구간 '+a.filter(v=>v!==null).length+'개</b>'+graph(a,labels)+'</section>';
}
function show(){
 let a=data[el('run').value][el('date').value],valid=a.filter(v=>v!==null);
 el('stats').textContent=valid.length?valid.length+'/144 구간　'+Math.min(...valid)+' – '+Math.max(...valid)+' %':'유효 기록 없음';
 el('zoom').innerHTML=graph(a,[0,4,8,12,16,20,24].map(h=>[h*6,h+'시']));
}
function reset(){
 let d=data[el('run').value];el('date').innerHTML='';
 for(let s of Object.keys(d))el('date').add(new Option(s,s));
 el('date').value=Object.keys(d).find(k=>d[k].every(v=>v!==null));show();
}
el('run').value='T3';el('run').onchange=reset;el('date').onchange=show;reset();
</script></html>"""
Path("data/view.html").write_text(html.replace("DATASET",json.dumps(trials)),encoding="utf-8")
