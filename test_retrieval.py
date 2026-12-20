import json, unittest, subprocess, shutil
from pathlib import Path
from fastapi.testclient import TestClient
from retrieval import build, search, evaluate
from api import app
ROOT=Path(__file__).resolve().parent

class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus=json.loads((ROOT/"corpus.json").read_text())
        cls.index=build(cls.corpus)
        cls.export=json.loads((ROOT/"index.json").read_text())

    def test_cited_evidence_is_verbatim(self):
        r=search(self.index,"expired worker lease token")
        self.assertEqual(r["evidence"]["id"],"api-02")
        original=next(p for p in self.corpus if p["id"]==r["evidence"]["id"])
        self.assertEqual(r["evidence"]["text"],original["text"])

    def test_unsupported_query_abstains(self):
        self.assertIsNone(search(self.index,"zebra astrophysics berkelium")["evidence"])

    def test_category_filter_and_limit(self):
        r=search(self.index,"retry backoff errors",category="Data Engineering",k=2)
        self.assertLessEqual(len(r["results"]),2)
        self.assertTrue(all(p["category"]=="Data Engineering" for p in r["results"]))

    def test_score_order_and_methods(self):
        for method in ("hybrid","bm25","lsa"):
            r=search(self.index,"database recovery replica",mode=method)
            scores=[p["score"] for p in r["results"]]
            self.assertEqual(scores,sorted(scores,reverse=True))
            self.assertEqual(r["evidence"]["id"],"ops-02")

    def test_deterministic_index(self):
        self.assertEqual(self.index["vocab"],self.export["vocab"])
        self.assertEqual([x["id"] for x in search(self.index,"model validation")["results"]],
                         [x["id"] for x in search(self.export,"model validation")["results"]])

    def test_evaluation_is_reproducible(self):
        judgments=json.loads((ROOT/"eval_queries.json").read_text())
        for mode in ("hybrid","bm25","lsa"):
            self.assertEqual(evaluate(self.export,judgments,mode),self.export["evaluation"][mode])

    def test_invalid_inputs(self):
        for kwargs in ({"k":0},{"mode":"unknown"},{"category":"unknown"}):
            with self.assertRaises(ValueError): search(self.index,"test",**kwargs)
        with self.assertRaises(ValueError): build(self.corpus+[self.corpus[0]])

    def test_api(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/health").json()["passages"],24)
            self.assertEqual(client.get("/api/search",params={"q":"database replica"}).status_code,200)
            self.assertEqual(client.get("/api/search",params={"q":"test","k":0}).status_code,422)
            self.assertEqual(client.get("/api/search",params={"q":"test","mode":"bad"}).status_code,400)
            self.assertEqual(client.get("/api/evaluation").status_code,200)
            self.assertEqual(client.get("/").status_code,200)

    @unittest.skipUnless(shutil.which("node"),"Node.js not available")
    def test_python_and_browser_ranking_parity(self):
        queries=[x["query"] for x in json.loads((ROOT/"eval_queries.json").read_text())]+["unicorn astrophysics"]
        payload=json.dumps(queries)
        script="const {retrieve}=require('./search.js');const i=require('./index.json');console.log(JSON.stringify("+payload+".map(q=>retrieve(i,q).results.map(x=>x.id))))"
        browser=json.loads(subprocess.check_output(["node","-e",script],cwd=ROOT,text=True))
        self.assertEqual(browser,[[p["id"] for p in search(self.export,q)["results"]] for q in queries])

if __name__=="__main__":unittest.main()
