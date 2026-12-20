"""DocTrace: deterministic BM25 + latent semantic retrieval, with verbatim evidence."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import argparse, json, math, re
import numpy as np
from sklearn.decomposition import TruncatedSVD

STOP=set("a an the and or of in to for is are be from by on with as at it its this that how what when do does did we our i you your should would can could where which must not than after before only".split())
TOKEN=re.compile(r"[a-z0-9]+")
ROOT=Path(__file__).resolve().parent

def tokens(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]

def build(corpus):
    if len(corpus)<3 or len({p["id"] for p in corpus})!=len(corpus):
        raise ValueError("Corpus must contain at least three passages with unique IDs")
    counts=[Counter(tokens(p["title"]+" "+p["text"])) for p in corpus]
    if not all(counts):
        raise ValueError("Each passage must have indexable text")
    vocab=sorted(set().union(*(c.keys() for c in counts)))
    df=np.array([sum(t in c for c in counts) for t in vocab],dtype=float)
    n=len(counts)
    idf=np.log((1+n)/(1+df))+1
    bm_idf=np.log(1+(n-df+.5)/(df+.5))
    matrix=np.array([[c[t] for t in vocab] for c in counts],dtype=float)
    matrix*=idf
    matrix/=np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1e-12)
    model=TruncatedSVD(n_components=min(12,n-1,len(vocab)-1),random_state=258)
    vectors=model.fit_transform(matrix)
    vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
    return {"version":1,"passages":corpus,"vocab":vocab,"idf":idf.tolist(),"bm_idf":bm_idf.tolist(),
            "components":model.components_.tolist(),"vectors":vectors.tolist(),
            "counts":[dict(c) for c in counts],"lengths":[sum(c.values()) for c in counts],
            "stop":sorted(STOP)}

def search(index, query, category="All", mode="hybrid", k=5):
    if not 1<=k<=10: raise ValueError("k must be 1–10")
    if mode not in {"hybrid","bm25","lsa"}: raise ValueError("Invalid mode")
    if category!="All" and category not in {p["category"] for p in index["passages"]}: raise ValueError("Unknown category")
    if len(query)>300: raise ValueError("Query exceeds 300 characters")
    terms=Counter(tokens(query)); lookup={v:i for i,v in enumerate(index["vocab"])}
    known={t:n for t,n in terms.items() if t in lookup}
    coverage=len(known)/max(1,len(terms))
    if not known or coverage<.25:
        return {"query":query,"coverage":coverage,"results":[],"evidence":None,"reason":"Insufficient indexed query terms"}
    q=np.zeros(len(lookup))
    for t,n in known.items(): q[lookup[t]]=n*index["idf"][lookup[t]]
    q/=max(np.linalg.norm(q),1e-12)
    qv=np.asarray(index["components"])@q
    qv/=max(np.linalg.norm(qv),1e-12)
    dense=np.asarray(index["vectors"])@qv
    avg=sum(index["lengths"])/len(index["lengths"])
    candidates=[]
    for i,p in enumerate(index["passages"]):
        if category!="All" and p["category"]!=category: continue
        counts=index["counts"][i]; norm=1.5*(.25+.75*index["lengths"][i]/avg)
        bm=sum(index["bm_idf"][lookup[t]]*counts.get(t,0)*2.5/(counts.get(t,0)+norm) for t in known)
        overlap=sorted(t for t in known if t in counts)
        candidates.append((i,bm,max(0,float(dense[i])),overlap))
    peak=max((c[1] for c in candidates),default=0)
    # A lexical evidence gate prevents a dense projection from inventing support.
    if peak<=0:
        return {"query":query,"coverage":coverage,"results":[],"evidence":None,"reason":"No evidence matches selected category"}
    result=[]
    for i,bm,semantic,overlap in candidates:
        if not overlap: continue
        lex=bm/peak
        score={"hybrid":.65*lex+.35*semantic,"bm25":lex,"lsa":semantic}[mode]
        if score<=0: continue
        result.append({**index["passages"][i],"score":round(score,8),"bm25":round(bm,8),
                       "cosine":round(semantic,8),"matched":overlap})
    result.sort(key=lambda p:(-p["score"],p["id"]))
    result=result[:k]
    return {"query":query,"coverage":coverage,"results":result,
            "evidence":result[0] if result else None,"reason":None if result else "No matching evidence"}

def evaluate(index, judgments, mode):
    ranks=[]; recalls=[]; precisions=[]
    for item in judgments:
        ids=[p["id"] for p in search(index,item["query"],mode=mode,k=5)["results"]]
        relevant=set(item["relevant"]); hits=[i+1 for i,x in enumerate(ids) if x in relevant]
        ranks.append(1/min(hits) if hits else 0)
        recalls.append(len(set(ids)&relevant)/len(relevant))
        precisions.append(len(set(ids)&relevant)/5)
    return {"queries":len(judgments),"recall_at_5":round(float(np.mean(recalls)),4),
            "mrr_at_5":round(float(np.mean(ranks)),4),"precision_at_5":round(float(np.mean(precisions)),4)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus",type=Path,default=ROOT/"corpus.json")
    parser.add_argument("--output",type=Path,default=ROOT/"index.json")
    parser.add_argument("--judgments",type=Path,default=ROOT/"eval_queries.json")
    args=parser.parse_args()
    index=build(json.loads(args.corpus.read_text()))
    judgments=json.loads(args.judgments.read_text())
    index["evaluation"]={mode:evaluate(index,judgments,mode) for mode in ("hybrid","bm25","lsa")}
    args.output.write_text(json.dumps(index,separators=(",",":"),allow_nan=False)+"\n")
    print(json.dumps(index["evaluation"],indent=2))

if __name__=="__main__": main()
