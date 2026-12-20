"""Local retrieval REST API. Public Pages dashboard uses the same exported model."""
from pathlib import Path
import json
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from retrieval import search

ROOT=Path(__file__).resolve().parent
app=FastAPI(title="DocTrace API",version="1.0.0")

def index():
    if not (ROOT/"index.json").exists():
        raise HTTPException(503,"Build index with python retrieval.py")
    return json.loads((ROOT/"index.json").read_text())

@app.get("/api/search")
def query(q:str=Query(...,min_length=1,max_length=300),category:str="All",mode:str="hybrid",k:int=Query(5,ge=1,le=10)):
    try: return search(index(),q,category,mode,k)
    except ValueError as e: raise HTTPException(400,str(e)) from e

@app.get("/api/evaluation")
def evaluation():
    return index()["evaluation"]

@app.get("/api/health")
def health():
    return {"status":"ok","passages":len(index()["passages"])}

@app.get("/",include_in_schema=False)
def home(): return FileResponse(ROOT/"index.html")

@app.get("/{asset}",include_in_schema=False)
def assets(asset:str):
    if asset not in {"index.json","search.js","style.css"}: raise HTTPException(404)
    return FileResponse(ROOT/asset)
