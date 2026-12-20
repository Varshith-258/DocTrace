/* Browser/Node implementation of the exported Python retrieval index. */
"use strict";
function retrieve(index, query, category="All", mode="hybrid", k=5) {
  const stop=new Set(index.stop), lookup=new Map(index.vocab.map((w,i)=>[w,i]));
  const tokens=(query.toLowerCase().match(/[a-z0-9]+/g)||[]).filter(w=>!stop.has(w));
  const terms=new Map(); tokens.forEach(w=>terms.set(w,(terms.get(w)||0)+1));
  const known=[...terms].filter(([w])=>lookup.has(w)), coverage=known.length/Math.max(1,terms.size);
  const empty=reason=>({query,coverage,results:[],evidence:null,reason});
  if(!known.length||coverage<.25)return empty("Insufficient indexed query terms");
  const norm=v=>Math.sqrt(v.reduce((s,x)=>s+x*x,0))||1;
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  let q=index.vocab.map(()=>0);
  known.forEach(([t,n])=>q[lookup.get(t)]=n*index.idf[lookup.get(t)]);
  let qn=norm(q);q=q.map(x=>x/qn);
  let v=index.components.map(row=>dot(row,q)), vn=norm(v);v=v.map(x=>x/vn);
  const avg=index.lengths.reduce((a,b)=>a+b,0)/index.lengths.length;
  let r=index.passages.flatMap((p,i)=>{
    if(category!=="All"&&p.category!==category)return [];
    let den=1.5*(.25+.75*index.lengths[i]/avg), counts=index.counts[i];
    const bm25=known.reduce((s,[t])=>{let c=Object.hasOwn(counts,t)?counts[t]:0;return s+index.bm_idf[lookup.get(t)]*c*2.5/(c+den)},0);
    const cosine=Math.max(0,dot(index.vectors[i],v)),matched=known.map(([t])=>t).filter(t=>Object.hasOwn(counts,t)).sort();
    return [{...p,bm25,cosine,matched}];
  });
  let peak=Math.max(0,...r.map(x=>x.bm25));
  if(!peak)return empty("No evidence matches selected category");
  r=r.filter(p=>p.matched.length).map(p=>{
    let lex=p.bm25/peak, score=mode==="bm25"?lex:mode==="lsa"?p.cosine:.65*lex+.35*p.cosine;
    return {...p,score:Number(score.toFixed(8)),bm25:Number(p.bm25.toFixed(8)),cosine:Number(p.cosine.toFixed(8))};
  }).filter(p=>p.score>0).sort((a,b)=>b.score-a.score||a.id.localeCompare(b.id)).slice(0,k);
  return {query,coverage,results:r,evidence:r[0]||null,reason:r.length?null:"No matching evidence"};
}
if(typeof module!=="undefined")module.exports={retrieve};
