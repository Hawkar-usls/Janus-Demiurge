"""Demiurge read-only intake of an I0 FLOW packet, replayed locally.
Does not authenticate transport, execute a scheduler or mutate the model.
"""
from flow_i0_wave import verify_packet

def accept_shadow(summary, receipt, state, history, packet):
    if not verify_packet(summary, receipt, state, history, packet):
        raise ValueError("FLOW_PACKET_REPLAY_FAILED")
    return {"status":"SHADOW_ADVICE_REPLAYED", "packet_sha256":packet["packet_sha256"],
            "decision":dict(packet["decision"]), "scheduler_dispatched":False,
            "weights_changed":False, "authority_delta":0}
