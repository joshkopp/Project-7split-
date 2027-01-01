# jamming
Done: swarm_sim/jamming.py, tests/test_jamming.py.
Model (assumed constants): PL = 40 + 27 log10(d) dB; noise -174 + 10log10(bw) + 10 dB;
loss = logistic((6 - SINR)/2). spot/sweep use 10% of bandwidth_hz; sweep is a sawtooth.
Backhaul: 20 dB clean margin, 30 dB processing gain, 2.4 GHz / 2 MHz.
Note for comm: at default range limits clean loss is about 0.01 or less, so the 0.9 edge cutoff only bites under interference.
Open: none.
