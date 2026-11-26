"""Compare a PULSCAN .pulscand with a Jerk PULSCAN -wmax 0 .jpulscand, matching on (z, harmonic, sigma rank)."""
import sys, numpy as np
A = np.genfromtxt(sys.argv[1], names=True); B = np.genfromtxt(sys.argv[2], names=True)
print("pulscan:", len(A), " jerk(w=0):", len(B))
ka = sorted(zip(A['z'], A['harmonic'], np.round(A['sigma'], 3), np.round(A['power'], 2)))
kb = sorted(zip(B['z'], B['harmonic'], np.round(B['sigma'], 3), np.round(B['power'], 2)))
sa = {(z, h, p) for z, h, s, p in ka}; sb = {(z, h, p) for z, h, s, p in kb}
print("matched on (z,harm,power to 0.01):", len(sa & sb))
for z, h, s, p in kb:
    if (z, h, p) not in sa: print("  only in jerk  : z=%g h=%d sigma=%.4f power=%.2f" % (z, h, s, p))
for z, h, s, p in ka:
    if (z, h, p) not in sb: print("  only in pulscan: z=%g h=%d sigma=%.4f power=%.2f" % (z, h, s, p))
m = {(z, h, p): s for z, h, s, p in ka}
d = [abs(s - m[(z, h, p)]) for z, h, s, p in kb if (z, h, p) in m]
print("max |dsigma| on matched: %.2e" % max(d))
dr = []
for i in range(len(B)):
    j = np.where((A['z'] == B['z'][i]) & (np.abs(A['power'] - B['power'][i]) < 0.01))[0]
    if len(j): dr.append(B['rbin'][i] - A['rbin'][j[0]])
print("rbin(jerk) - rbin(pulscan): unique values", sorted(set(np.round(dr, 2)))[:10])
