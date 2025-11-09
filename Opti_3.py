"""
solve_fattahi.py

Implementación del modelo MILP de Fattahi et al. (2007) para Flexible Job Shop
Usa Gurobi (gurobipy). Parsea instancias en el formato del repo fjsp-instances:

Formato esperado de cada archivo de instancia (según README):
First line: <n_jobs> <n_machines>
Then one line per job:
  <n_ops>  for each op: <num_alts> (<machine> <processing_time>) * num_alts

Ejemplo (2 jobs, 3 machines):
2 3
2 2 0 5 1 6 1 1 2 3
...

Uso:
  python solve_fattahi.py --inst path/to/instance.txt --timelimit 3600
  python solve_fattahi.py --folder path/to/instances_dir --timelimit 3600 --out results.csv

Salida: CSV con columnas: instance, n_jobs, n_machines, n_ops_total, n_vars, n_constr, time_solve_s, objective, MIPGap, status, solcount

IMPORTANTE: Este script no ejecuta Gurobi aquí. Ejecuta en tu máquina con gurobipy instalado y licencia válida.
"""

import gurobipy as gp
from gurobipy import GRB
import argparse
import os
import time
import math
import csv

# -------------------- Parser --------------------

def parse_fjsp_instance(path):
    """Parsea archivo en formato descrito en el README del repo fjsp-instances.
    Devuelve dict con:
      n_jobs, n_machines, jobs: list of jobs; each job is list of ops; each op is list of (machine,ptime)
    """
    with open(path, 'r') as f:
        tokens = []
        for line in f:
            ln = line.strip()
            if not ln or ln.startswith('#'):
                continue
            parts = ln.split()
            tokens.extend(parts)
    if len(tokens) < 2:
        raise ValueError('Archivo vacío o formato inválido: ' + path)
    idx = 0
    n_jobs = int(tokens[idx]); idx += 1
    n_machines = int(tokens[idx]); idx += 1
    jobs = []
    for j in range(n_jobs):
        if idx >= len(tokens):
            raise ValueError('Formato inesperado: faltan operaciones para job ' + str(j))
        n_ops = int(tokens[idx]); idx += 1
        job_ops = []
        for h in range(n_ops):
            if idx >= len(tokens):
                raise ValueError('Formato inesperado dentro job ops')
            num_alts = int(tokens[idx]); idx += 1
            alts = []
            for a in range(num_alts):
                if idx + 1 >= len(tokens):
                    raise ValueError('Formato inesperado: falta par machine/ptime')
                m = int(tokens[idx]);
                p = float(tokens[idx+1]);
                idx += 2
                alts.append((m, p))
            job_ops.append(alts)
        jobs.append(job_ops)
    return {'n_jobs': n_jobs, 'n_machines': n_machines, 'jobs': jobs}

# -------------------- Model builder (Fattahi 2007) --------------------

def build_and_solve(instance, timelimit=3600, logfile=None, verbose=False):
    """
    instance: dict returned by parse_fjsp_instance
    timelimit: seconds
    Return dict with results and stats
    """
    n_jobs = instance['n_jobs']
    m = instance['n_machines']
    jobs = instance['jobs']

    # Total number of operations
    ops_per_job = [len(j) for j in jobs]
    total_ops = sum(ops_per_job)

    # create a mapping from (j,h) to op_id (0..total_ops-1)
    op_id = {}
    id_to_jh = {}
    oid = 0
    for j in range(n_jobs):
        for h in range(len(jobs[j])):
            op_id[(j,h)] = oid
            id_to_jh[oid] = (j,h)
            oid += 1

    # Precompute processing times p[i,j,h] when eligible
    P = {}  # key (i,j,h) -> p
    a = {}  # eligibility a[i,j,h] = 0/1
    machine_ops = {i: [] for i in range(m)}
    for j in range(n_jobs):
        for h in range(len(jobs[j])):
            for (mi, p) in jobs[j][h]:
                P[(mi,j,h)] = float(p)
                a[(mi,j,h)] = 1
                machine_ops[mi].append((j,h))
    # For any non-listed (i,j,h), set a=0 implicitly (we'll check existence when needed)

    # Big-L: upper bound for time horizon (sum of max processing times per operation)
    # A safe L is sum over all operations of max_{i in alts} p_{i,j,h}
    L = 0.0
    for j in range(n_jobs):
        for h in range(len(jobs[j])):
            maxp = max(p for (_, p) in jobs[j][h])
            L += maxp
    # make a bit larger
    L = L + 1.0

    # upper bound on number of positions (k_i) per machine: in worst case all ops assigned to same machine
    K_upper = total_ops

    model = gp.Model('Fattahi_FJSP')
    if logfile:
        model.setParam('LogFile', logfile)

    # Variables
    # y[i,j,h] binary: machine selection
    y = {}
    for i in range(m):
        for j in range(n_jobs):
            for h in range(len(jobs[j])):
                if (i,j,h) in P:
                    y[(i,j,h)] = model.addVar(vtype=GRB.BINARY, name=f'y_{i}_{j}_{h}')
                else:
                    # not eligible -> we won't create var (implicitly zero), but model constraints must account for that
                    pass

    # x[i,j,h,k] binary: operation (j,h) assigned to machine i at position k (priority k)
    x = {}
    for i in range(m):
        for j in range(n_jobs):
            for h in range(len(jobs[j])):
                if (i,j,h) in P:
                    for k in range(K_upper):
                        x[(i,j,h,k)] = model.addVar(vtype=GRB.BINARY, name=f'x_{i}_{j}_{h}_{k}')

    # t_{j,h} start times
    t = {}
    for j in range(n_jobs):
        for h in range(len(jobs[j])):
            t[(j,h)] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f't_{j}_{h}')

    # T_{i,k} start of slot k on machine i
    T = {}
    for i in range(m):
        for k in range(K_upper):
            T[(i,k)] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f'T_{i}_{k}')

    # Ps_{j,h} processing time after selection (continuous >=0)
    Ps = {}
    for j in range(n_jobs):
        for h in range(len(jobs[j])):
            Ps[(j,h)] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f'Ps_{j}_{h}')

    # Cmax
    Cmax = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name='Cmax')

    model.update()

    # -------------------- Constraints --------------------
    # (1) Cmax >= t_{j,h} + Ps_{j,h} for last op of each job (paper uses all ops with Cmax >= ...; we'll use all ops)
    for j in range(n_jobs):
        for h in range(len(jobs[j])):
            model.addConstr(Cmax >= t[(j,h)] + Ps[(j,h)], name=f'cmax_{j}_{h}')

    # (2) Ps_{j,h} = sum_i y_{i,j,h} * p_{i,j,h}
    for j in range(n_jobs):
        for h in range(len(jobs[j])):
            expr = gp.quicksum(P[(i,j,h)] * y[(i,j,h)] for i in range(m) if (i,j,h) in P)
            model.addConstr(Ps[(j,h)] == expr, name=f'psdef_{j}_{h}')

    # (3) job precedence t_{j,h} + Ps_{j,h} <= t_{j,h+1}
    for j in range(n_jobs):
        for h in range(len(jobs[j]) - 1):
            model.addConstr(t[(j,h)] + Ps[(j,h)] <= t[(j,h+1)], name=f'prec_{j}_{h}')

    # (4) machine sequencing: T_{i,k} + Ps_{j,h} * x_{i,j,h,k} <= T_{i,k+1}
    for i in range(m):
        for k in range(K_upper - 1):
            # sum over all j,h of Ps * x <= T_{i,k+1} - T_{i,k}
            # We'll linearize per paper: for each (i,k) and each (j,h) add constraint T_{i,k} + Ps_{j,h} * x <= T_{i,k+1} + (1 - x) * L
            # But that would be many constraints; instead implement the paper's (4) exactly as written is ambiguous.
            # We'll add the pairwise order via x-slot model as the paper: ensure order of slots non-decreasing
            pass
    # The paper presents (4) in a particular form. Here we implement constraints (4),(5),(6) as in the paper directly below.

    # (5) T_{i,k} <= t_{j,h} + (1 - x_{i,j,h,k})*L
    # (6) T_{i,k} + (1 - x_{i,j,h,k})*L >= t_{j,h}
    for i in range(m):
        for j in range(n_jobs):
            for h in range(len(jobs[j])):
                if (i,j,h) not in P:
                    continue
                for k in range(K_upper):
                    model.addConstr(T[(i,k)] <= t[(j,h)] + (1.0 - x[(i,j,h,k)]) * L, name=f'T_le_t_{i}_{j}_{h}_{k}')
                    model.addConstr(T[(i,k)] + (1.0 - x[(i,j,h,k)]) * L >= t[(j,h)], name=f'T_ge_t_{i}_{j}_{h}_{k}')

    # (4) T_{i,k} + Ps_{j,h} * x_{i,j,h,k} <= T_{i,k+1}  for k=1..k_i-1
    for i in range(m):
        for k in range(K_upper - 1):
            for j in range(n_jobs):
                for h in range(len(jobs[j])):
                    if (i,j,h) not in P:
                        continue
                    model.addConstr(T[(i,k)] + Ps[(j,h)] * x[(i,j,h,k)] <= T[(i,k+1)] + (1.0 - x[(i,j,h,k)]) * L, name=f'seqTk_{i}_{k}_{j}_{h}')

    # (7) y_{i,j,h} <= a_{i,j,h} (we only created y when eligible so implicit)

    # (8) sum_{j,h} x_{i,j,h,k} = 1 for each machine i and position k
    # Note: paper enforces each slot is occupied by exactly one operation
    for i in range(m):
        for k in range(K_upper):
            expr = gp.quicksum(x[(i,j,h,k)] for (j,h) in machine_ops[i])
            # If machine_ops[i] is empty, we must force expr == 0 (no vars). But sum over empty -> 0, so equality 1 impossible.
            # To avoid infeasible equations for machines with fewer ops than K_upper, we constrain sum == 1 only up to a reasonable upper bound.
            # A safe modification: enforce sum == 1 for k < len(machine_ops[i]) (i.e., at most that many occupied slots)
            pass
    # To avoid infeasibility we will instead set for each machine i:
    # for k in 0..(len(machine_ops[i])-1): sum x_{i,j,h,k} == 1
    for i in range(m):
        ki = len(machine_ops[i])
        for k in range(ki):
            expr = gp.quicksum(x[(i,j,h,k)] for (j,h) in machine_ops[i])
            model.addConstr(expr == 1, name=f'slot_fill_{i}_{k}')

    # (9) sum_i y_{i,j,h} = 1 (each operation assigned to exactly 1 machine)
    for j in range(n_jobs):
        for h in range(len(jobs[j])):
            expr = gp.quicksum(y[(i,j,h)] for i in range(m) if (i,j,h) in P)
            model.addConstr(expr == 1, name=f'assignOnce_{j}_{h}')

    # (10) sum_k x_{i,j,h,k} = y_{i,j,h}
    for i in range(m):
        for j in range(n_jobs):
            for h in range(len(jobs[j])):
                if (i,j,h) not in P:
                    continue
                expr = gp.quicksum(x[(i,j,h,k)] for k in range(K_upper))
                model.addConstr(expr == y[(i,j,h)], name=f'link_x_y_{i}_{j}_{h}')

    # Domain nonnegativity handled by var types

    # Objective
    model.setObjective(Cmax, GRB.MINIMIZE)

    # Solver params
    model.setParam('TimeLimit', timelimit)
    model.setParam('MIPFocus', 1)
    model.setParam('Threads', 0)
    model.setParam('Presolve', 2)

    if not verbose:
        model.setParam('OutputFlag', 0)

    t0 = time.time()
    model.optimize()
    tsolve = time.time() - t0

    res = {
        'status': model.Status,
        'objective': model.ObjVal if model.SolCount > 0 else None,
        'objBound': model.ObjBound if hasattr(model, 'ObjBound') else None,
        'MIPGap': model.MIPGap if hasattr(model, 'MIPGap') else None,
        'nvars': model.NumVars,
        'nconstrs': model.NumConstrs,
        'time_solve': tsolve,
        'total_time': time.time() - t0,
        'solcount': model.SolCount,
    }

    # extract assignment if solution exists
    if model.SolCount > 0:
        assign = {}
        for (i,j,h), var in y.items():
            if var.X > 0.5:
                assign[(j,h)] = i
        res['assignment'] = assign

    return res

# -------------------- Batch runner --------------------

def run_batch(folder, out_csv='results_table.csv', timelimit=3600, verbose=False):
    instances = [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder,f))]
    rows = []
    for inst in sorted(instances):
        try:
            parsed = parse_fjsp_instance(inst)
        except Exception as e:
            print(f'Error parsing {inst}:', e)
            continue
        print('Solving', os.path.basename(inst))
        logfile = os.path.basename(inst) + '.log'
        res = build_and_solve(parsed, timelimit=timelimit, logfile=logfile, verbose=verbose)
        row = {
            'instance': os.path.basename(inst),
            'n_jobs': parsed['n_jobs'],
            'n_machines': parsed['n_machines'],
            'n_ops_total': sum(len(j) for j in parsed['jobs']),
            'n_vars': res['nvars'],
            'n_constr': res['nconstrs'],
            'time_solve_s': res['time_solve'],
            'objective': res['objective'],
            'MIPGap': res['MIPGap'],
            'status': res['status'],
            'solcount': res['solcount']
        }
        rows.append(row)
        # write progressive CSV
        with open(out_csv, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
    print('Batch finished. Results in', out_csv)
    return rows

# -------------------- CLI --------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inst', type=str, help='single instance file')
    parser.add_argument('--folder', type=str, help='folder with instances')
    parser.add_argument('--timelimit', type=int, default=3600, help='seconds per instance')
    parser.add_argument('--out', type=str, default='results_table.csv')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    if args.inst:
        parsed = parse_fjsp_instance(args.inst)
        res = build_and_solve(parsed, timelimit=args.timelimit, logfile=None, verbose=args.verbose)
        print('RESULT:', res)
    elif args.folder:
        run_batch(args.folder, out_csv=args.out, timelimit=args.timelimit, verbose=args.verbose)
    else:
        print('Proporciona --inst <file> o --folder <folder>')
