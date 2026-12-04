"""Per-time-step cost and memory of the components of one SBTM/blob PIC step (two-stream setup, d_v = 3).

Components:
  pic        Lorentz push, position update, deposition and field update (utils.vlasov_step)
  blob       KDE score at all particles (utils.score_blob)
  sbtm_train K = 100 ISM mini-batch steps (batch 20,000) on the particles (utils.train_score_model)
  sbtm_eval  evaluation of s_theta at all particles
  collision  collision force U^eta at all particles (utils.collision)
  collision_f32score  same, with the score array in float32 (the dtype of the network output)
  step_blob  one full time step with the blob score (as in experiments/vlasov-landau-two-stream.py)
  step_sbtm  one full time step with SBTM (evaluate, K ISM steps, collision)

Each component runs in its own process so that its peak device memory can be read from
`memory_stats()["peak_bytes_in_use"]` (GPU). XLA's compile-time buffer assignment
(`memory_analysis()`, temporary + argument + output bytes) is reported as well; it is available on CPU too.

Usage:
  python experiments/profile_components.py --n 1000000 --gpu 0 --out data/profile.json
"""
import argparse
import json
import os
import subprocess
import sys
import time

COMPONENTS = ["pic", "blob", "sbtm_train", "sbtm_eval", "collision", "collision_f32score", "step_blob", "step_sbtm"]


def run_component(args):
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import optax
    from flax import nnx
    from src import utils, score_model

    jax.config.update("jax_enable_x64", True)
    n, M, dv, k, c, alpha, dt = args.n, 100, 3, 0.2, 2.4, 1 / 200, 0.05
    L = 2 * jnp.pi / k
    eta = L / M
    cells = (jnp.arange(M) + 0.5) * eta
    w = L / n
    key_x, key_v = jr.split(jr.PRNGKey(0))
    x = jr.uniform(key_x, (n,)) * L
    vh = jr.normal(key_v, (n // 2, dv)).at[:, 0].add(c)
    v = jnp.vstack([vh, -vh])
    E = jnp.cumsum(utils.evaluate_charge_density(x, cells, eta, w) - 1) * eta
    s_exact = -v + jnp.tanh(c * v[:, :1]) * jnp.zeros(dv).at[0].set(c)
    jax.block_until_ready((x, v, E, s_exact))
    dev = jax.devices()[0]

    def peak():
        st = dev.memory_stats() if hasattr(dev, "memory_stats") else None
        return None if not st else st.get("peak_bytes_in_use")

    base_peak = peak()
    xla_bytes = None
    if args.component == "pic":
        fn = lambda: utils.vlasov_step(x, v, E, cells, eta, dt, L, w)
        comp = jax.jit(utils.vlasov_step).lower(x, v, E, cells, eta, dt, L, w).compile()
    elif args.component == "blob":
        fn = lambda: utils.score_blob(x, v, cells, eta)
        idx = jnp.floor(x / eta).astype(jnp.int32) % M
        m = int(jnp.max(jnp.bincount(idx, length=M)))
        comp = utils._score_blob_local_impl.lower(x, v, cells, eta, 1e-12, None, ((m + 99) // 100) * 100).compile()
    elif args.component in ("sbtm_train", "sbtm_eval"):
        model = score_model.MLPScoreModel(1, dv, hidden_dims=(256, 256))
        opt = nnx.Optimizer(model, optax.adamw(2e-4))
        if args.component == "sbtm_train":
            fn = lambda: utils.train_score_model(model, opt, x, v, jr.PRNGKey(1), batch_size=args.batch_size,
                                                 num_batch_steps=args.K)
            batch = (x[:args.batch_size], v[:args.batch_size])
            graphdef, state = nnx.split((model, opt))

            def one_step(state, batch, key):
                mdl, op = nnx.merge(graphdef, state)
                utils.score_step(mdl, op, batch, key)
                return nnx.state((mdl, op))
            comp = jax.jit(one_step).lower(state, batch, jr.PRNGKey(0)).compile()
        else:
            fn = lambda: model(x, v)
            graphdef, state = nnx.split(model)
            comp = jax.jit(lambda st, x, v: nnx.merge(graphdef, st)(x, v)).lower(state, x, v).compile()
    elif args.component in ("collision", "collision_f32score"):
        if args.component == "collision_f32score":  # score stored in single precision, as output by s_theta
            s_exact = s_exact.astype(jnp.float32)
        fn = lambda: utils.collision(x, v, s_exact, eta, -dv, L, w)
        win = utils.compute_window_params(n, eta, L)
        comp = utils.collision_rolling.lower(x, v, s_exact, eta, -dv, L, w, window_size=win).compile()
    elif args.component in ("step_blob", "step_sbtm"):
        C = 0.24
        if args.component == "step_sbtm":
            model = score_model.MLPScoreModel(1, dv, hidden_dims=(256, 256))
            opt = nnx.Optimizer(model, optax.adamw(2e-4))

        def fn():
            x1, v1, E1 = utils.vlasov_step(x, v, E, cells, eta, dt, L, w)
            if args.component == "step_sbtm":
                s = model(x1, v1)
                utils.train_score_model(model, opt, x1, v1, jr.PRNGKey(1), batch_size=args.batch_size,
                                        num_batch_steps=args.K)
            else:
                s = utils.score_blob(x1, v1, cells, eta)
            Q = utils.collision(x1, v1, s, eta, -dv, L, w)
            return v1 - dt * C * Q
        comp = None
    else:
        raise ValueError(args.component)
    try:
        if comp is None:
            raise ValueError("no single compiled function")
        ma = comp.memory_analysis()
        xla_bytes = dict(temp=ma.temp_size_in_bytes, argument=ma.argument_size_in_bytes,
                         output=ma.output_size_in_bytes)
    except Exception as e:  # noqa: BLE001
        xla_bytes = dict(error=str(e))

    if args.compile_only:
        print(json.dumps(dict(component=args.component, n=n, device=dev.device_kind, xla_bytes=xla_bytes)))
        return
    jax.block_until_ready(fn())  # compile + warm up
    times = []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        times.append(time.perf_counter() - t0)
    res = dict(component=args.component, n=n, device=dev.device_kind, time_s=min(times), times=times,
               peak_bytes=peak(), base_peak_bytes=base_peak, xla_bytes=xla_bytes)
    print(json.dumps(res))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=20_000)
    p.add_argument("--component", default=None, choices=COMPONENTS)
    p.add_argument("--compile_only", action="store_true", help="only report XLA buffer sizes")
    p.add_argument("--components", nargs="+", default=COMPONENTS)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.component:
        return run_component(args)
    results = []
    for comp in args.components:
        cmd = [sys.executable, os.path.abspath(__file__), "--component", comp, "--n", str(args.n),
               "--reps", str(args.reps), "--K", str(args.K), "--batch_size", str(args.batch_size)]
        if args.gpu is not None:
            cmd += ["--gpu", str(args.gpu)]
        if args.compile_only:
            cmd += ["--compile_only"]
        out = subprocess.run(cmd, capture_output=True, text=True)
        line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
        if not line:
            print(out.stdout[-2000:], out.stderr[-4000:])
            results.append(dict(component=comp, n=args.n, error=out.stderr[-500:]))
            continue
        r = json.loads(line[-1])
        print(f"{comp:11s} n={args.n:.0e} time={r.get('time_s')} peak={r.get('peak_bytes')} xla={r['xla_bytes']}", flush=True)
        results.append(r)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
