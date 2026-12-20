"""Optional offline multiple-shooting optimizer for fixed_plans.json (CasADi / IPOPT)."""

import json
from pathlib import Path

import casadi as c
import numpy as np

from navigation import MIX


def build(ids, M=5):
    x = c.SX.sym("x", 16)
    u = c.SX.sym("u", 3)
    t = c.SX.sym("t")
    p = x[:3]
    v = x[3:6]
    q = x[6:10]
    w = x[10:13]
    r = x[13:]
    for i in range(M):
        r = (10 * r + u) / 11
        a = c.DM(MIX[ids].T) @ (r * r)
        z = c.vertcat(
            2 * (q[1] * q[3] + q[0] * q[2]),
            2 * (q[2] * q[3] - q[0] * q[1]),
            1 - 2 * (q[1] ** 2 + q[2] ** 2),
        )
        air = v - c.vertcat(
            1.8 + 0.5 * c.sin(t),
            -0.8 - c.if_else(c.logic_and(t >= 9, t < 12), 1.2, 0),
            0,
        )
        v += 0.01 * (a[0] * z - c.vertcat(0, 0, 9.81) - 0.1 * air * c.norm_2(air))
        p += 0.01 * v
        w += 0.01 * c.vertcat(
            10 * a[1] - w[1] * w[2], 10 * a[2] + w[0] * w[2], 5 * a[3]
        )
        q += 0.005 * c.vertcat(-c.dot(q[1:], w), q[0] * w + c.cross(q[1:], w))
        q /= c.norm_2(q)
        t = t + 0.01
    return c.Function("f", [x, u, c.symvar(t)[0]], [c.vertcat(p, v, q, w, r)])


def solve(m, recipe):
    ids = [m ^ 1, m ^ 2, m ^ 3]
    N = len(recipe["controls"])
    o = c.Opti()
    X = o.variable(16, N + 1)
    U = o.variable(3, N)
    f = build(ids)
    start = np.array(recipe["start"])
    o.subject_to(X[:, 0] == start)
    o.subject_to(
        X[:, 1:] == f.map(N)(X[:, :-1], U, np.arange(N)[None, :] * 0.05 + 8.0201)
    )
    o.subject_to(o.bounded(0.345, U, 2.89 if m < 2 else 2.895))
    o.subject_to(c.sum1(X[7:9, :] ** 2) < (0.343 if m < 2 else 0.344))
    o.subject_to(X[2, :-1] > 0)
    p = X[:3, -1]
    v = X[3:6, -1]
    w = X[10:13, -1]

    def cost(x, lim):
        return c.sumsqr(c.fmax(0, c.sqrt(c.sumsqr(x) + 1e-9) / lim - 1))

    if m < 2:
        obj = (
            cost(p[:2], 0.48)
            + cost(v[:2], 0.2)
            + ((v[2] + 0.28) / 0.2) ** 2
            + cost(X[7:9, -1], 0.06)
            + cost(w[2], 1.48)
            + cost(w[:2], 3.5)
            + (p[2] + 0.001) ** 2 * 1000
        )
    else:
        obj = (
            cost(p[:2], 0.42)
            + cost(v[:2], 0.255)
            + ((v[2] + 0.26) / 0.2) ** 2
            + cost(X[7:9, -1], 0.058)
            + 8 * cost(w[2], 1.478)
            + cost(w[:2], 6)
            + (p[2] + 0.0009) ** 2 * 1000
        )
    o.minimize(
        obj
        + 0.0001 * c.sumsqr(U[:, 1:] - U[:, :-1])
        + (0.00001 if m < 2 else 0.000003) * c.sumsqr(X[10:12, :])
    )
    o.set_initial(X, np.repeat(start[:, None], N + 1, axis=1))
    o.set_initial(X[2, :], np.linspace(10, 0, N + 1))
    o.set_initial(U[0, :], 0.34)
    o.set_initial(U[1:, :], 2)
    o.set_initial(X[12, :], np.linspace(0, 1.6, N + 1))
    o.solver(
        "ipopt",
        {
            "print_time": False,
            "ipopt.print_level": 0,
            "ipopt.max_iter": 170,
            "ipopt.tol": 1e-5,
        },
    )
    s = o.solve()
    return s.value(U).T


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("fixed_plans.json").read_text())
    for motor, recipe in data.items():
        result = solve(int(motor) - 1, recipe)
        print(
            motor,
            "maximum change in scaled RPM",
            np.max(np.abs(result - recipe["controls"])),
        )
        recipe["controls"] = result.tolist()
    Path("regenerated.json").write_text(json.dumps(data, indent=2))
