"""Link-level BLER table for the UE <-> gNB radio link, simulated with NVIDIA Sionna.

5G NR PUSCH (Sionna 2.x, PyTorch): LDPC transport block, QAM per MCS table 1,
DMRS-based LS channel estimation + LMMSE detection, over a 3GPP TR 38.901
TDL-C fading channel (delay spread 100 ns, 3.5 GHz, UE speed 0-3 m/s), SISO.
For each MCS we sweep the average SNR (dB) and count transport-block errors (CRC).

Output: bler_tdl.csv with columns mcs, tbs_bits, snr_db, n_tb, n_err, bler.
The file is appended point by point, so an interrupted run can be resumed.

Usage:  python sionna_radio/bler_table.py [--prb 24] [--mcs 4 8 12 16 20 24 27]
Needs Sionna (see requirements.txt in this folder); about an hour on a laptop CPU.
"""
import argparse, csv, os, time
import torch, sionna
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter, PUSCHReceiver
from sionna.phy.channel import OFDMChannel
from sionna.phy.channel.tr38901 import TDL

p = argparse.ArgumentParser()
p.add_argument("--prb", type=int, default=24)
p.add_argument("--mcs", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24, 27])
p.add_argument("--batch", type=int, default=128)
p.add_argument("--max_tb", type=int, default=384)     # TBs per SNR point at most
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "bler_tdl.csv"))
a = p.parse_args()

sionna.phy.config.seed = 476
torch.set_num_threads(os.cpu_count())

done = set()
if os.path.exists(a.out):
    with open(a.out) as f:
        done = {(int(r["mcs"]), float(r["snr_db"])) for r in csv.DictReader(f)}
else:
    with open(a.out, "w") as f:
        f.write("mcs,tbs_bits,snr_db,n_tb,n_err,bler\n")

start = -6.0
for mcs in a.mcs:
    pc = PUSCHConfig()
    pc.carrier.subcarrier_spacing = 30          # numerology mu = 1, slot = 0.5 ms
    pc.carrier.n_size_grid = a.prb
    pc.tb.mcs_table = 1
    pc.tb.mcs_index = mcs
    tx = PUSCHTransmitter(pc)
    rx = PUSCHReceiver(tx)                      # LS channel estimation, LMMSE detector
    tdl = TDL("C", delay_spread=100e-9, carrier_frequency=3.5e9, min_speed=0.0, max_speed=3.0)
    channel = OFDMChannel(tdl, tx.resource_grid, normalize_channel=True)
    snr, first_ok = start, None
    while snr <= 30.0:
        n = err = 0
        if (mcs, snr) not in done:
            no = 10 ** (-snr / 10)               # unit average symbol energy
            t0 = time.time()
            with torch.no_grad():
                while n < a.max_tb:
                    x, b = tx(a.batch)
                    b_hat = rx(channel(x, no), no)
                    err += int((b_hat != b).any(-1).sum()); n += a.batch
                    if err >= 100:               # enough errors for a stable estimate
                        break
            with open(a.out, "a") as f:
                f.write(f"{mcs},{pc.tb_size},{snr},{n},{err},{err / n:.5f}\n")
            print(f"mcs {mcs:2d} tbs {pc.tb_size:6d} snr {snr:5.1f} dB  bler {err / n:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        else:
            with open(a.out) as f:
                r = [r for r in csv.DictReader(f) if int(r["mcs"]) == mcs and float(r["snr_db"]) == snr][0]
            n, err = int(r["n_tb"]), int(r["n_err"])
        bler = err / n
        if first_ok is None and bler < 0.9:
            first_ok = snr
        if bler <= 0.01:                         # well below the 10% link-adaptation target
            break
        snr += 1.0 if 0.1 <= bler < 0.9 else 2.0  # fine steps around the target only
    start = (first_ok if first_ok is not None else start) - 2.0
