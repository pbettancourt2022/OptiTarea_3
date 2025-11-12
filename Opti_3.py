"""
Solver for Fattahi et al. (2007) flexible job-shop MILP (reformulated)
Produces a CSV table with: instance, n_jobs, n_machines, n_operations, n_vars, n_constr, time_s, obj, gap, solver_time

How to use:
 - Put this file in the same folder that contains `instances.json` and the `fattahi/` folder with the instance .txt files.
 - Requires Gurobi and gurobipy, and Python 3.8+.
 - Run: python fjsp_fattahi_gurobi.py

Notes:
 - The original Fattahi model (uses xi and T_mi,k variables) is implemented in the paper.
   This script implements an equivalent MILP reformulation using pairwise ordering variables z_{o,p,i}.
   This keeps the model simpler to build programmatically and is a standard exact formulation.
 - Time limit is set to 3600 seconds per instance (one hour) as requested.
 - If the parser does not match your instance text format, adjust `parse_instance_file()` accordingly.

Outputs:
 - results.csv in the same directory with the requested columns.
 - a .log file per instance from Gurobi (optional, controlled by `write_logs`).

"""

import json
import os
import sys
import math
import time
from collections import namedtuple

# Gurobi import
try:
    import gurobipy as gp
    from gurobipy import GRB
except Exception as e:
    print("Error importing gurobipy. Make sure Gurobi is installed and gurobipy is in your PYTHONPATH.")
    raise

Instance = namedtuple('Instance', ['name','jobs','machines','optimum','path'])

# PARAMETERS
TIME_LIMIT = 3600  # seconds
WRITE_LOGS = True
OUTPUT_CSV = 'results.csv'
LARGE_M = 10**6

# Solver parameter defaults (you can change)
GUROBI_PARAMS = {
    'TimeLimit': TIME_LIMIT,
    'MIPFocus': 1,
    'Threads': 0,
    'Presolve': 2,
}


# ------------------ Parsing utilities ------------------
def load_instances_json(path='instances.json'):
    with open(path,'r') as f:
        data = json.load(f)
    instances = [Instance(d['name'], d.get('jobs'), d.get('machines'), d.get('optimum'), d['path']) for d in data]
    return instances


def parse_instance_file(filepath):
    """
    Tries to parse a flexible job shop instance file used in SchedulingLab fattahi set.
    Two common formats are handled (be defensive):
      1) First line: n_jobs n_machines
         Then for each job j: an integer h_j (number of ops) followed by h_j groups where each group:
             r (num machine alternatives) then r pairs (machineIndex processingTime)
      2) Each job on one line containing for each op: r m1 p1 m2 p2 ...
    Returns:
       ops: list of operation ids (tuples (job,op_index))
       capable: dict mapping op -> list of (machine_index (0-based), processing_time)
       n_jobs, n_machines
    """
    with open(filepath,'r') as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith('#')]

    # try format 1
    tokens0 = lines[0].split()
    try:
        n_jobs = int(tokens0[0])
        n_machines = int(tokens0[1]) if len(tokens0) > 1 else None
    except Exception:
        # fallback: infer from content
        n_jobs = None
        n_machines = None

    capable = {}
    ops = []
    if n_jobs is not None and n_machines is not None:
        # try to parse as format 1 or similar
        idx = 1
        for j in range(n_jobs):
            parts = lines[idx].split()
            idx += 1
            # parts may be like: h_j followed by everything, or be a long line representing ops
            # detect if first token is number of operations
            try:
                possible_h = int(parts[0])
                # then rest encode ops
                cursor = 1
                for h in range(possible_h):
                    r = int(parts[cursor]); cursor += 1
                    alt = []
                    for _ in range(r):
                        m = int(parts[cursor]); p = int(parts[cursor+1]); cursor += 2
                        alt.append((m-1, p))
                    op = (j, h)
                    ops.append(op)
                    capable[op] = alt
                # if cursor didn't consume all, that's okay
            except Exception:
                # treat the whole line as many op entries: we'll split by reading groups
                parts_all = parts
                cursor = 0
                h = 0
                while cursor < len(parts_all):
                    r = int(parts_all[cursor]); cursor += 1
                    alt = []
                    for _ in range(r):
                        m = int(parts_all[cursor]); p = int(parts_all[cursor+1]); cursor += 2
                        alt.append((m-1, p))
                    op = (j, h)
                    ops.append(op)
                    capable[op] = alt
                    h += 1
        return ops, capable, n_jobs, n_machines
    # fallback: more heuristic parsing when header absent
    # assume each line corresponds to a job, with ops encoded as r m p ...
    ops = []
    capable = {}
    inferred_machines = set()
    for j, line in enumerate(lines):
        tokens = line.split()
        cursor = 0
        h = 0
        while cursor < len(tokens):
            r = int(tokens[cursor]); cursor += 1
            alt = []
            for _ in range(r):
                m = int(tokens[cursor]); p = int(tokens[cursor+1]); cursor += 2
                alt.append((m-1,p))
                inferred_machines.add(m-1)
            op = (j,h)
            ops.append(op)
            capable[op] = alt
            h += 1
    n_jobs = max(op[0] for op in ops) + 1
    n_machines = max(inferred_machines) + 1 if inferred_machines else None
    return ops, capable, n_jobs, n_machines


# ------------------ Model builder (pairwise ordering formulation) ------------------

def build_and_solve_instance(inst: Instance, base_folder='.', gurobi_params=GUROBI_PARAMS, write_log=WRITE_LOGS):
    path = os.path.join(base_folder, inst.path)
    ops, capable, n_jobs, n_machines = parse_instance_file(path)
    # number operations
    op_list = ops
    op_index = {op:i for i,op in enumerate(op_list)}
    num_ops = len(op_list)

    # processing times per op per machine
    P = {}  # P[(op, machine)] = time
    capable_machines = {}
    for op in op_list:
        alts = capable[op]
        capable_machines[op] = [m for m,_ in alts]
        for m,p in alts:
            P[(op,m)] = p

    # precedence pairs within each job
    precedences = []
    for j in range(n_jobs):
        job_ops = [op for op in op_list if op[0]==j]
        job_ops_sorted = sorted(job_ops, key=lambda x: x[1])
        for a,b in zip(job_ops_sorted, job_ops_sorted[1:]):
            precedences.append((a,b))

    # big M: sum of all processing times
    sumP = sum(P.values())
    M = sumP + 1000

    # create model
    m = gp.Model(inst.name)
    if write_log:
        m.setParam('LogFile', f'{inst.name}.log')
    for k,v in gurobi_params.items():
        try:
            m.setParam(k, v)
        except Exception:
            pass

    # Variables
    # y_{op,m} binary assignment
    y = {}
    for op in op_list:
        for mm in capable_machines[op]:
            y[(op,mm)] = m.addVar(vtype=GRB.BINARY, name=f'y_{op[0]}_{op[1]}_m{mm}')
    # start times t_op
    t = {op: m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f't_{op[0]}_{op[1]}') for op in op_list}
    # makespan
    Cmax = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name='Cmax')

    # pairwise ordering variables z_{op,p,m} for every unordered pair of distinct ops and machine
    z = {}
    # To reduce number of variables: only create z for pairs that share at least one common capable machine
    pairs = []
    for i in range(num_ops):
        for j in range(i+1, num_ops):
            op_i = op_list[i]; op_j = op_list[j]
            common = set(capable_machines[op_i]).intersection(capable_machines[op_j])
            if common:
                for mm in common:
                    z[(op_i,op_j,mm)] = m.addVar(vtype=GRB.BINARY, name=f'z_{op_i[0]}_{op_i[1]}__{op_j[0]}_{op_j[1]}_m{mm}')
                pairs.append((op_i,op_j))

    m.update()

    # Objective
    m.setObjective(Cmax, GRB.MINIMIZE)

    # Constraints
    # 1) Cmax >= completion time of each op
    for op in op_list:
        # Ps op = sum_m y*(p)
        # linearize: completion = t_op + sum_m y_{op,m}*P(op,m) <= Cmax
        m.addConstr(t[op] + gp.quicksum(y[(op,mm)]*P[(op,mm)] for mm in capable_machines[op]) <= Cmax, name=f'makespan_{op[0]}_{op[1]}')

    # 2) each op assigned to exactly one machine
    for op in op_list:
        m.addConstr(gp.quicksum(y[(op,mm)] for mm in capable_machines[op]) == 1, name=f'assign_{op[0]}_{op[1]}')

    # 3) precedence constraints within job
    for a,b in precedences:
        # t_a + processing(a) <= t_b
        m.addConstr(t[a] + gp.quicksum(y[(a,mm)]*P[(a,mm)] for mm in capable_machines[a]) <= t[b], name=f'prec_{a}_{b}')

    # 4) disjunctive machine constraints via ordering variables
    # For each pair (i,j) and machine m common: if both assigned to m then impose either i before j or j before i
    for (op_i,op_j,mm), zvar in z.items():
        pij = P[(op_i,mm)]; pji = P[(op_j,mm)]
        # if both assigned to mm and z=1 -> i before j: t_i + p_i <= t_j + M*(1 - z)
        m.addConstr(t[op_i] + pij <= t[op_j] + M*(1 - zvar) + M*(1 - y[(op_i,mm)]) + M*(1 - y[(op_j,mm)]), name=f'order1_{op_i}_{op_j}_m{mm}')
        # if z=0 -> j before i: t_j + p_j <= t_i + M*(z)
        m.addConstr(t[op_j] + pji <= t[op_i] + M*zvar + M*(1 - y[(op_i,mm)]) + M*(1 - y[(op_j,mm)]), name=f'order2_{op_i}_{op_j}_m{mm}')
        # Note: The additional big-M terms with (1 - y) deactivate constraints when one or both ops not assigned to mm

    m.update()

    start_time = time.time()
    m.optimize()
    end_time = time.time()

    # Collect stats
    nvars = m.NumVars
    nconstr = m.NumConstrs
    runtime = end_time - start_time
    status = m.Status
    obj = m.objVal if m.SolCount>0 else None
    gap = m.MIPGap if hasattr(m,'MIPGap') else (m.Params.MIPGap if hasattr(m.Params,'MIPGap') else None)
    solve_time = m.Runtime if hasattr(m,'Runtime') else runtime

    return {
        'instance': inst.name,
        'n_jobs': n_jobs,
        'n_machines': n_machines,
        'n_operations': num_ops,
        'n_vars': nvars,
        'n_constr': nconstr,
        'time_s': runtime,
        'obj': obj,
        'gap': gap,
        'solver_time_reported': solve_time,
        'status': status,
    }


# ------------------ Main loop ------------------

def main():
    base = '.'
    instances = load_instances_json(os.path.join(base,'instances.json'))
    results = []
    for inst in instances:
        print(f"Solving {inst.name} at path {inst.path} ...")
        try:
            res = build_and_solve_instance(inst, base_folder=base)
            results.append(res)
            print(f"Done {inst.name}: obj={res['obj']} time={res['time_s']:.1f}s gap={res['gap']}")
        except gp.GurobiError as ge:
            print(f"Gurobi error on {inst.name}: {ge}")
        except Exception as e:
            print(f"Error solving {inst.name}: {e}")

    # write CSV
    import csv
    keys = ['instance','n_jobs','n_machines','n_operations','n_vars','n_constr','time_s','obj','gap','solver_time_reported','status']
    with open(OUTPUT_CSV,'w',newline='') as csvf:
        writer = csv.DictWriter(csvf, fieldnames=keys)
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"Results written to {OUTPUT_CSV}")

if __name__ == '__main__':
    main()
