"""Single-layer downlink over a cached effective SINR trace."""
from functools import lru_cache

import torch
from sionna.phy.nr.utils import MCSDecoderNR, TransportBlockNR
from sionna.phy.utils import db_to_lin
from sionna.sys import OuterLoopLinkAdaptation, PHYAbstraction

PDSCH = 1
TABLE = 1
DATA_RE = 10 * 12 * 12  # 10 PRBs, 12 subcarriers and 12 data symbols
TARGET = 0.10


@lru_cache(maxsize=1)
def radio():
    """Share interpolated curves and fixed NR payload sizes, never OLLA state."""
    decoder = MCSDecoderNR(device='cpu')
    blocks = TransportBlockNR(device='cpu')
    phy = PHYAbstraction(mcs_decoder_fun=decoder, transport_block_fun=blocks,
                         snr_db_interp_min_max_delta=(-15., 35.01, .1), device='cpu')
    indices = torch.arange(29, dtype=torch.int32)
    order, rate = decoder(indices, TABLE, PDSCH)
    payload, _, _ = blocks.transport_block_size(order, rate, order * DATA_RE)
    return phy, payload


class Downlink:
    def __init__(self, users):
        self.phy, self.payload = radio()
        self.olla = OuterLoopLinkAdaptation(
            self.phy, users, bler_target=TARGET, delta_up=.45,
            offset_min=-8., offset_max=8., device='cpu')
        self.re = torch.full((users,), DATA_RE, dtype=torch.int32)
        self.harq = torch.full_like(self.re, -1)

    def reset(self, estimates_db, actual_db):
        self.olla.reset()
        self.harq.fill_(-1)
        self.estimated = db_to_lin(torch.as_tensor(estimates_db, dtype=torch.float32))
        self.actual = db_to_lin(torch.as_tensor(actual_db, dtype=torch.float32))

    @torch.no_grad()
    def transmit(self, slot, user, draw):
        # Every user is a candidate for the entire allocation. Only the winner
        # transmits. Consume the previous slot's ACK/NACK exactly once.
        candidates = self.olla(self.re, harq_feedback=self.harq,
                               sinr_eff=self.estimated[slot],
                               mcs_table_index=TABLE, mcs_category=PDSCH)
        selected = slice(user, user + 1)
        mcs = candidates[selected]
        if mcs.item() < 0:
            raise RuntimeError('No MCS available for PDSCH')
        _, _, _, tbler, _ = self.phy(
            mcs, sinr_eff=self.actual[slot, selected], num_allocated_re=self.re[selected],
            mcs_table_index=TABLE, mcs_category=PDSCH)
        probability = tbler.item()
        if not 0 <= probability <= 1:
            raise RuntimeError(f'Invalid transport block error probability {probability}')
        # Use common slot/user draws across schedulers instead of Sionna's
        # internal sample. Count only NR information bits, excluding CRC.
        ack = int(draw >= probability)
        self.harq.fill_(-1)
        self.harq[user] = ack
        bits = int(self.payload[mcs.item()])
        return dict(mcs=mcs.item(), tb_bits=bits, tbler=probability, ack=ack,
                    delivered_bits=ack * bits, offset_db=self.olla.offset[user].item())

