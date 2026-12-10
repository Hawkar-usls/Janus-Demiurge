import unittest
import torch
from janus_model.cognitive_proprioception_r3 import fixture,select,forecast,experiment
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.cognitive_innervation_r2 import seal
class Proprioception(unittest.TestCase):
    def test_graph_route(self):
        g,d,route,a,o=fixture(1)
        self.assertEqual(select(g,"R",o,3,"GRAPH"),route)
        self.assertEqual(len(select(g,"R",o,3,"FLAT")),3)
    def test_budget(self):
        g,d,r,a,o=fixture(1)
        with self.assertRaises(ValueError):select(g,"R",o,9,"GRAPH")
    def test_forecast_hold_unknown(self):
        r=forecast([(0,1),(1,2)],[(0,1),(2,0)])
        self.assertEqual(r["transition_hits"],1)
        self.assertEqual(r["unknown"],1)
    def test_native_and_chain(self):
        torch.set_num_threads(1)
        m=JanusTinyTransformer(JanusModelConfig()).eval()
        scores,journal=experiment(m,"a"*64,2)
        self.assertEqual(scores["GRAPH"]["correct_source_retrieval"],2)
        self.assertEqual(scores["GRAPH"]["forward_passes"],scores["FLAT"]["forward_passes"])
        self.assertEqual(len(journal),4)
        for i,row in enumerate(journal):
            self.assertEqual(row["sha256"],seal({k:v for k,v in row.items() if k!="sha256"}))
            self.assertEqual(row["parent_sha256"],journal[i-1]["sha256"] if i else None)
            self.assertTrue(all(x["topography"]["input_tokens"]<=128 for x in row["pages"]))
