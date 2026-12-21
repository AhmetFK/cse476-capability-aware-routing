"""Radio access delay driven by a Sionna link-level BLER table.

One transfer (request uplink, reply downlink, or a directory query) of ``size``
bytes from/to a UE takes

    delay = proc + scheduling (+ UL grant) + slot alignment
            + n_tb slots + HARQ/RLC retransmissions

where n_tb = ceil(8*size / TBS(MCS)). The MCS is chosen by link adaptation from
the UE's SINR (3GPP TR 38.901 UMi street-canyon path loss + shadowing at its
position in the cell); every transmission of a transport block fails with the
Sionna BLER at that MCS and SINR (no HARQ combining gain: conservative).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent


class RadioModel:
    def __init__(self, cfg_path: Path = HERE / "radio.yaml") -> None:
        self.cfg = c = yaml.safe_load(cfg_path.read_text())
        t = pd.read_csv(HERE / c["bler_csv"])
        self.mcs = sorted(t["mcs"].unique())
        self.tbs = {m: int(t.loc[t.mcs == m, "tbs_bits"].iloc[0]) for m in self.mcs}
        # BLER curve per MCS: SINR grid -> BLER (clipped to [1e-4, 1]), interpolated in log domain
        self.curves = {}
        for m in self.mcs:
            g = t[t.mcs == m].sort_values("snr_db")
            self.curves[m] = (g["snr_db"].to_numpy(), np.log10(np.clip(g["bler"].to_numpy(), 1e-4, 1.0)))

    # --- link level ---
    def bler(self, mcs: int, sinr_db: float) -> float:
        x, y = self.curves[mcs]
        return float(10 ** np.interp(sinr_db, x, y, left=0.0, right=y[-1]))  # below grid: BLER 1

    def select_mcs(self, sinr_db: float) -> int:
        ok = [m for m in self.mcs if self.bler(m, sinr_db) <= self.cfg["target_bler"]]
        return max(ok) if ok else self.mcs[0]

    # --- geometry and link budget ---
    def position_sinr(self, rng: np.random.Generator) -> tuple[float, float]:
        """(UL SINR, DL SINR) in dB for a UE dropped uniformly over the cell area."""
        g, b = self.cfg["geometry"], self.cfg["link_budget"]
        d2 = math.sqrt(rng.uniform(g["r_min_m"] ** 2, g["r_max_m"] ** 2))
        d3 = math.hypot(d2, g["h_bs_m"] - g["h_ut_m"])
        fc = g["fc_ghz"]
        pl_los = 32.4 + 21 * math.log10(d3) + 20 * math.log10(fc)            # TR 38.901 UMi-SC
        p_los = min(18 / d2, 1.0) * (1 - math.exp(-d2 / 36)) + math.exp(-d2 / 36)
        if rng.random() < p_los:
            pl = pl_los + rng.normal(0, 4.0)
        else:
            pl_nlos = 35.3 * math.log10(d3) + 22.4 + 21.3 * math.log10(fc) - 0.3 * (g["h_ut_m"] - 1.5)
            pl = max(pl_los, pl_nlos) + rng.normal(0, 7.82)
        bw = b["n_prb"] * 12 * b["scs_khz"] * 1e3
        noise = -174 + 10 * math.log10(bw)
        dl_tx = b["gnb_tx_dbm"] + 10 * math.log10(b["n_prb"] / b["gnb_carrier_prb"])
        ul = b["ue_tx_dbm"] - pl - (noise + b["nf_gnb_db"]) - b["interference_margin_db"]
        dl = dl_tx - pl - (noise + b["nf_ue_db"]) - b["interference_margin_db"]
        return ul, dl

    # --- one transfer ---
    def delay(self, size_bytes: int, sinr_db: float, uplink: bool, rng: np.random.Generator) -> float:
        c = self.cfg
        mcs = self.select_mcs(sinr_db)
        p_err = self.bler(mcs, sinr_db)
        n_tb = math.ceil(8 * size_bytes / self.tbs[mcs])
        extra = 0.0                                   # TBs go in consecutive slots; HARQ in parallel
        for _ in range(n_tb):
            t = 0.0
            for _rlc in range(1 + c["rlc_max_retx"]):   # after the last RLC try: radio link failure
                fails = 0
                while fails < c["harq_max_tx"] and rng.random() < p_err:
                    fails += 1
                if fails < c["harq_max_tx"]:
                    t += fails * c["harq_rtt_ms"]
                    break
                t += c["harq_max_tx"] * c["harq_rtt_ms"] + c["rlc_retx_ms"]
            extra = max(extra, t)
        sched = c["ul_grant_ms"] if uplink else c["dl_sched_ms"]
        return c["proc_ms"] + sched + rng.uniform(0, c["slot_ms"]) + n_tb * c["slot_ms"] + extra
