"""
Solver model for Meridian Logistics night-shift assignment.
Instance: FG-88C1DACCD6
Solver: OR-Tools CP-SAT

Reconciliation notes (brief governs over stale data block, per Section G/H):
- J14 eligibility taken from brief Section B (M2, M3), NOT the stale data block (which omitted M3).
  Section F's provisional bar on J14/M3 is explicitly waived by Section G.
- Section A: each line <= 4 jobs, EXCEPT M1 which must run EXACTLY 3 (Section E2, hard rule,
  overrides the general <=4 cap for M1 specifically with an equality).
- Section E ("use at least four lines") is guidance only -- NOT encoded as a constraint.
- Section C: listed job pairs must not share a line.
- Section D: tier precedence (lower tier number = higher priority); M1=tier1 ... M6=tier6.
"""

from ortools.sat.python import cp_model

machines = ["M1", "M2", "M3", "M4", "M5", "M6"]
tier_index = {m: i for i, m in enumerate(machines)}  # M1->0 (highest priority) ... M6->5

jobs = [f"J{i}" for i in range(1, 19)]

cost = {
    "J1":  {"M1":3,"M2":8,"M3":11,"M4":10,"M5":12,"M6":13},
    "J2":  {"M1":7,"M2":2,"M3":10,"M4":11,"M5":8,"M6":13},
    "J3":  {"M1":9,"M2":13,"M3":1,"M4":11,"M5":9,"M6":12},
    "J4":  {"M1":11,"M2":10,"M3":1,"M4":10,"M5":8,"M6":2},
    "J5":  {"M1":12,"M2":9,"M3":12,"M4":12,"M5":13,"M6":3},
    "J6":  {"M1":13,"M2":9,"M3":9,"M4":9,"M5":2,"M6":7},
    "J7":  {"M1":10,"M2":13,"M3":1,"M4":13,"M5":7,"M6":11},
    "J8":  {"M1":7,"M2":7,"M3":12,"M4":3,"M5":7,"M6":11},
    "J9":  {"M1":1,"M2":11,"M3":8,"M4":13,"M5":13,"M6":9},
    "J10": {"M1":12,"M2":2,"M3":11,"M4":13,"M5":13,"M6":13},
    "J11": {"M1":8,"M2":9,"M3":7,"M4":9,"M5":8,"M6":3},
    "J12": {"M1":3,"M2":7,"M3":13,"M4":11,"M5":7,"M6":10},
    "J13": {"M1":8,"M2":11,"M3":1,"M4":13,"M5":12,"M6":13},
    "J14": {"M1":9,"M2":11,"M3":1,"M4":8,"M5":11,"M6":9},
    "J15": {"M1":8,"M2":1,"M3":8,"M4":9,"M5":11,"M6":10},
    "J16": {"M1":8,"M2":10,"M3":11,"M4":3,"M5":8,"M6":9},
    "J17": {"M1":9,"M2":13,"M3":11,"M4":8,"M5":2,"M6":8},
    "J18": {"M1":11,"M2":8,"M3":13,"M4":1,"M5":10,"M6":7},
}

# Eligibility reconciled per brief Section B, with J14 corrected per Section G
# (data block's eligibility.J14=["M2"] is the stale snapshot; brief Section B + G says M2, M3)
eligibility = {
    "J1":  ["M1","M3","M4"],
    "J2":  ["M1","M2","M4"],
    "J3":  ["M2","M3","M5","M6"],
    "J4":  ["M1","M3","M5","M6"],
    "J5":  ["M3","M6"],
    "J6":  ["M1","M3","M5","M6"],
    "J7":  ["M1","M2","M3"],
    "J8":  ["M2","M4","M6"],
    "J9":  ["M1","M5"],
    "J10": ["M1","M2","M3","M4"],
    "J11": ["M3","M4","M5","M6"],
    "J12": ["M1","M4"],
    "J13": ["M3","M4","M6"],
    "J14": ["M2","M3"],   # reconciled: Section G waives Section F's bar on M3
    "J15": ["M1","M2","M5"],
    "J16": ["M2","M3","M4","M6"],
    "J17": ["M2","M3","M5"],
    "J18": ["M3","M4","M5","M6"],
}

conflicts = [("J11","J16"), ("J10","J17"), ("J15","J4"), ("J15","J9"), ("J12","J17")]
precedence = [("J12","J18"), ("J9","J6"), ("J17","J5"), ("J10","J13")]  # (a,b): tier(a) < tier(b)

model = cp_model.CpModel()

x = {}
for j in jobs:
    allowed = [tier_index[m] for m in eligibility[j]]
    x[j] = model.NewIntVarFromDomain(cp_model.Domain.FromValues(allowed), f"x_{j}")

# Capacity: M1 exactly 3 (Section E2, hard equality); all other lines <= 4 (Section A)
for m in machines:
    idx = tier_index[m]
    bools = []
    for j in jobs:
        b = model.NewBoolVar(f"{j}_on_{m}")
        model.Add(x[j] == idx).OnlyEnforceIf(b)
        model.Add(x[j] != idx).OnlyEnforceIf(b.Not())
        bools.append(b)
    if m == "M1":
        model.Add(sum(bools) == 3)
    else:
        model.Add(sum(bools) <= 4)

# Separations: these pairs must not share a line
for a, b in conflicts:
    model.Add(x[a] != x[b])

# Tier precedence: lower tier index = higher priority (M1=0 ... M6=5)
for a, b in precedence:
    model.Add(x[a] < x[b])

# Objective: total cost, via element constraints
cost_vars = []
for j in jobs:
    cv = model.NewIntVar(0, 20, f"cost_{j}")
    coeffs = [cost[j][m] for m in machines]
    model.AddElement(x[j], coeffs, cv)
    cost_vars.append(cv)

total_cost = model.NewIntVar(0, 300, "total_cost")
model.Add(total_cost == sum(cost_vars))
model.Minimize(total_cost)

solver = cp_model.CpSolver()
solver.parameters.num_search_workers = 8
solver.parameters.max_time_in_seconds = 30
status = solver.Solve(model)

print("Status:", solver.StatusName(status))
if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    assignment = {j: machines[solver.Value(x[j])] for j in jobs}
    obj = solver.Value(total_cost)
    print("Objective:", obj)
    print("Assignment:")
    for j in jobs:
        print(f"  {j}: {assignment[j]}  (cost {cost[j][assignment[j]]})")

    # sanity re-check all constraints manually
    counts = {m: 0 for m in machines}
    for j in jobs:
        counts[assignment[j]] += 1
    print("Line counts:", counts)
    assert counts["M1"] == 3, "M1 count violated"
    for m in machines:
        if m != "M1":
            assert counts[m] <= 4, f"{m} capacity violated"
    for j in jobs:
        assert assignment[j] in eligibility[j], f"{j} eligibility violated"
    for a, b in conflicts:
        assert assignment[a] != assignment[b], f"conflict {a}-{b} violated"
    for a, b in precedence:
        assert tier_index[assignment[a]] < tier_index[assignment[b]], f"precedence {a}-{b} violated"
    print("ALL CONSTRAINTS VERIFIED OK")

    import json
    print("\nJSON assignment:")
    print(json.dumps(assignment))
else:
    print("No solution found.")
