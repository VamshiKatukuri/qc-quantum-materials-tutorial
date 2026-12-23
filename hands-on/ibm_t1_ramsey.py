"""Measure T1 and T2* of real superconducting qubits on IBM Quantum hardware.

Experiment 1 (T1)      X, wait tau, measure.          P(1) = A exp(-tau/T1) + B
Experiment 2 (Ramsey)  SX, wait tau, Rz(2 pi f tau), SX, measure.
                       P(1) = A exp(-tau/T2*) cos(2 pi f' tau + phi) + B

Several well separated qubits are measured in parallel in one job, which costs
the same QPU time as one qubit. Every point is the average over many shots.

Running on hardware needs qiskit, qiskit-ibm-runtime, scipy, matplotlib and a saved
IBM Quantum account (QiskitRuntimeService.save_account).
    python ibm_t1_ramsey.py --backend ibm_kingston
Refitting the lecture data needs no account.
    python ibm_t1_ramsey.py --data ibm_kingston_2026-12-20.json
"""
import argparse, datetime, json
import numpy as np
from scipy.optimize import curve_fit


def t1_model(t, A, T, B):
    return A * np.exp(-t / T) + B


def ramsey_model(t, A, T, f, ph, B):
    return A * np.exp(-t / T) * np.cos(2 * np.pi * f * t + ph) + B


def pick_qubits(backend, n):
    """Good, typical qubits with low readout error, T1 in the upper half of the device, no common neighbours."""
    props = backend.properties()
    rows = []
    for q in range(backend.num_qubits):
        try:
            rows.append((q, props.t1(q), props.t2(q), props.readout_error(q)))
        except Exception:
            pass
    rows = [r for r in rows if r[1] and r[2] and r[3] is not None]
    lo, hi = np.percentile([r[1] for r in rows], [40, 90])
    cand = sorted([r for r in rows if lo <= r[1] <= hi and r[3] < 0.012 and r[2] > 0.5 * r[1]], key=lambda r: r[3])
    nb = {}
    for a, b in backend.coupling_map.get_edges():
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    pick = []
    for r in cand:
        near = {r[0]} | nb.get(r[0], set())
        for m in list(near):
            near |= nb.get(m, set())
        if not any(p[0] in near for p in pick):
            pick.append(r)
        if len(pick) == n:
            break
    return pick


def run(backend_name, nq, shots, t1_max_us, ramsey_max_us, fringes):
    from qiskit import QuantumCircuit
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    backend = QiskitRuntimeService().backend(backend_name)
    dt = backend.target.dt
    pick = pick_qubits(backend, nq)
    qs = [p[0] for p in pick]
    print('qubits', qs)
    to_dt = lambda t: int(round(t / dt / 16)) * 16   # delays in multiples of 16 samples
    t1_d = [to_dt(t) for t in np.linspace(0, t1_max_us * 1e-6, 31)]
    ra_d = [to_dt(t) for t in np.linspace(0, ramsey_max_us * 1e-6, 61)]
    f = fringes / (ramsey_max_us * 1e-6)              # virtual detuning in Hz
    n = len(qs)
    circs = []
    for d in t1_d:
        c = QuantumCircuit(n, n)
        c.x(range(n))
        if d:
            c.delay(d, range(n), unit='dt')
        c.measure(range(n), range(n))
        circs.append(c)
    for d in ra_d:
        c = QuantumCircuit(n, n)
        c.sx(range(n))
        if d:
            c.delay(d, range(n), unit='dt')
        c.rz(2 * np.pi * f * d * dt, range(n))
        c.sx(range(n))
        c.measure(range(n), range(n))
        circs.append(c)
    isa = generate_preset_pass_manager(optimization_level=0, backend=backend, initial_layout=qs).run(circs)
    job = SamplerV2(mode=backend).run(isa, shots=shots)
    print('job', job.job_id(), '(waiting in the queue)')
    res = job.result()
    P = np.array([[np.mean(r.data.c.to_bool_array(order='little')[:, k]) for k in range(n)] for r in res])
    return dict(backend=backend_name, date=datetime.date.today().isoformat(), job=job.job_id(), shots=shots,
                ramsey_detuning_MHz=f / 1e6,
                qubits=[dict(qubit=p[0], cal_T1_us=p[1] * 1e6, cal_T2_us=p[2] * 1e6, readout_error=p[3]) for p in pick],
                t1_tau_us=[d * dt * 1e6 for d in t1_d], t1_p1=P[:len(t1_d)].T.tolist(),
                ramsey_tau_us=[d * dt * 1e6 for d in ra_d], ramsey_p1=P[len(t1_d):].T.tolist())


def fit_and_plot(d, png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t1, tr, f0 = np.array(d['t1_tau_us']), np.array(d['ramsey_tau_us']), d['ramsey_detuning_MHz']
    nq = len(d['qubits'])
    fig, ax = plt.subplots(nq, 2, figsize=(11, 2.6 * nq), squeeze=False)
    for k, q in enumerate(d['qubits']):
        y1, yr = np.array(d['t1_p1'][k]), np.array(d['ramsey_p1'][k])
        p1, c1 = curve_fit(t1_model, t1, y1, p0=[0.95, t1.max() / 3, 0.02])
        p2, c2 = curve_fit(ramsey_model, tr, yr, p0=[0.48, tr.max() / 2, f0, 0, 0.5])
        e1, e2 = np.sqrt(c1[1, 1]), np.sqrt(c2[1, 1])
        print(f"qubit {q['qubit']:4d}  T1 = {p1[1]:5.0f} ± {e1:3.0f} us (IBM calibration {q['cal_T1_us']:.0f} us)"
              f"   T2* = {p2[1]:5.0f} ± {e2:3.0f} us   fringe {p2[2] * 1e3:.1f} kHz (set {f0 * 1e3:.1f} kHz)")
        tt = np.linspace(0, t1.max(), 400)
        ax[k, 0].plot(t1, y1, 'o', color='#005b7f', ms=4)
        ax[k, 0].plot(tt, t1_model(tt, *p1), color='#f39100')
        ax[k, 0].set_title(f"qubit {q['qubit']}   T1 = {p1[1]:.0f} ± {e1:.0f} µs", fontsize=10)
        tt = np.linspace(0, tr.max(), 800)
        ax[k, 1].plot(tr, yr, 'o', color='#179c7d', ms=4)
        ax[k, 1].plot(tt, ramsey_model(tt, *p2), color='#f39100')
        ax[k, 1].set_title(f"qubit {q['qubit']}   T2* = {p2[1]:.0f} ± {e2:.0f} µs", fontsize=10)
        for a in ax[k]:
            a.set_ylim(-0.03, 1.03)
            a.set_ylabel('P(1)')
    ax[-1, 0].set_xlabel('wait time τ (µs)')
    ax[-1, 1].set_xlabel('wait time τ (µs)')
    fig.suptitle(f"{d['backend']}, {d['date']}, {d['shots']} shots per point")
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    print('plot written to', png)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backend', help='IBM backend to run on, e.g. ibm_kingston')
    ap.add_argument('--data', help='refit a saved JSON file instead of running')
    ap.add_argument('--qubits', type=int, default=4, help='number of qubits measured in parallel (default 4)')
    ap.add_argument('--shots', type=int, default=1000)
    ap.add_argument('--t1-max', type=float, default=900, help='longest T1 delay in µs (default 900)')
    ap.add_argument('--ramsey-max', type=float, default=300, help='longest Ramsey delay in µs (default 300)')
    ap.add_argument('--fringes', type=float, default=6, help='Ramsey fringes over the sweep (default 6)')
    a = ap.parse_args()
    if a.data:
        d = json.load(open(a.data))
        stem = a.data.rsplit('.', 1)[0]
    elif a.backend:
        d = run(a.backend, a.qubits, a.shots, a.t1_max, a.ramsey_max, a.fringes)
        stem = f"{a.backend}_{d['date']}"
        json.dump(d, open(stem + '.json', 'w'), indent=1)
        print('data written to', stem + '.json')
    else:
        ap.error('give --backend to run on hardware or --data to refit saved data')
    fit_and_plot(d, stem + '.png')
