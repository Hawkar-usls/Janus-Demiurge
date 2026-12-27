"""Five published clock comparisons. No generated labels or inferred trajectories."""
import hashlib
import json
import math
from pathlib import Path

import torch
from hrain_graph_engine import HrainGraphEngine
from janus_model.extensions.temporal_address import seal, verified
from janus_model.model import JanusModelConfig, JanusTinyTransformer
from tools.chronos_relativity_r1 import C2, check, REF, PATH, read_blob
from tools.tachyon_clock_blind_r1 import fit, predict

OUT = Path("gravity")
OUT.mkdir(exist_ok=True)


def observations():
    doc, digest = read_blob(PATH, REF)
    lab = doc["physical"]["lab"]
    sky = doc["physical"]["skytree"]
    # Signed rate of the second relative to the first. Gradients convention
    # converted from spectroscopic shift to rate per upward unit of length.
    def pair(name, year, axis, potential, measured, sigma, source, basis):
        check(math.isfinite(measured) and potential*measured > 0 and sigma > 0)
        return dict(name=name, publication=year, axis=axis, delta_phi=potential,
                    observed=measured, sigma=sigma, source=source, basis=basis,
                    gr=potential/C2, epoch=None, absolute_time=None)
    rows = [
        pair("JILA", 2022, "↑ на мм", -lab["theory_per_mm"]*C2,
             -lab["frequency_gradient_per_mm"], lab["uncertainty"], lab["source"],
             "gradient per mm, potential from published expected slope"),
        pair("Wisconsin", 2022, "↑ на см", 10.9e-19*C2, 12.4e-19,
             math.hypot(.7,2.5)*1e-19, "https://arxiv.org/abs/2207.07145",
             "gradient per cm, expected slope, stat/sys in quadrature"),
        pair("NIST", 2010, "↑ 33 см", .33*9.80665, 4.1e-17, 1.6e-17,
             "https://doi.org/10.1126/science.1192720", "height times standard g, approximate"),
        pair("RIKEN → UT", 2016, "↓ около 15 м", -148.14, -1652.9e-18, 5.9e-18,
             "https://arxiv.org/abs/1608.07650", "independent geodetic potential, metres squared per second squared"),
        pair("Tokyo Skytree", 2020, "↑ 452,596 м", sky["height_m"]*sky["g_m_s2"],
             49337.8e-18, 4.3e-18, "https://indico.icranet.org/event/1/contributions/622/attachments/299/362/MG16.pdf#page=16",
             "laser ranging and local g versus optical clocks")]
    return rows, digest


def navigate(r, reverse=False):
    # Signed differences to first order. Pairs never share a reference by default.
    sign = -1 if reverse else 1
    return dict(delta_phi=sign*r["delta_phi"], rate=sign*r["observed"],
                offset_s_per_reference_day=sign*r["observed"]*86400,
                uncertainty_s_per_day=r["sigma"]*86400, absolute_epoch=None)


def train(rows):
    # Physics-informed calibration only. Neither sign nor GR scaling is learned.
    torch.manual_seed(26)
    torch.set_num_threads(1)
    cfg = JanusModelConfig(vocab_size=32, context_length=2, d_model=16,
                           n_heads=2, n_layers=1, dropout=0.)
    model = JanusTinyTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    def features(r):
        return [int(r["delta_phi"] > 0), 12+math.floor(math.log10(abs(r["delta_phi"])))]
    x = torch.tensor([features(r) for r in rows])
    y = torch.tensor([math.log(r["observed"]/r["gr"]) for r in rows])
    for _ in range(32):
        loss = (model(x)[0][:,-1,0]-y).square().mean()
        check(torch.isfinite(loss).item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    # TACHYON learns a positive dimensionless correction, not an absolute date.
    correction = fit([dict(x=[math.log(abs(r["delta_phi"]))], label=r["observed"]/r["gr"])
                      for r in rows], "x")
    path = OUT / "clock-calibration.pt"
    torch.save(dict(model=model.state_dict(), config=cfg.to_dict(), optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(), tachyon=correction, steps=32), path)
    @torch.no_grad()
    def estimate(r):
        z = torch.tensor([features(r)])
        return dict(janus=r["gr"]*math.exp(model(z)[0][0,-1,0].item()),
                    tachyon=r["gr"]*predict(correction, [math.log(abs(r["delta_phi"]))]))
    return estimate, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows, parent = observations()
    estimate, checkpoint = train(rows[:-1])
    test = rows[-1]
    forecasts = estimate(test)
    error = {k: abs(v/test["observed"]-1) for k,v in dict(gr=test["gr"], **forecasts).items()}
    print("CLOCK TEST", forecasts, error)
    graph = HrainGraphEngine()
    for r in rows:
        f, b = navigate(r), navigate(r, True)
        check(f["rate"] == -b["rate"] and f["offset_s_per_reference_day"] == -b["offset_s_per_reference_day"])
        a = graph.add_node("local_reference", dict(frame=r["name"]))
        z = graph.add_node("clock_comparison", dict(**r, forward=f, reverse=b))
        graph.add_edge(a, z)
    result = seal(dict(nodes=graph.nodes, edges=graph.edges, registry_sha256=parent,
                       checkpoint_sha256=checkpoint, fit_n=4, holdout="Tokyo Skytree",
                       forecasts=forecasts, absolute_relative_error=error, status="RESEARCH_HOLD",
                       scope="Retrospective aggregate calibration, known GR law, no independent fresh exam",
                       authority=False))
    path = OUT / "clock-map.json"
    path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
    check(verified(json.loads(path.read_text())))
    html = Path(__file__).with_suffix(".html").read_text()
    (OUT / "index.html").write_text(html.replace("/*DATA*/",path.read_text().replace("<",r"\u003c")))
    print("CLOCK MAP", len(graph.nodes), len(graph.edges), result["sha256"], checkpoint)


if __name__ == "__main__":
    main()
