import numpy as np
import casadi as ca
import matplotlib
matplotlib.use('Agg')  # <-- add this
import matplotlib.pyplot as plt

import imageio.v2 as imageio
import numpy as np
import matplotlib.pyplot as plt

def save_video(result):
    X = result["X"]
    targets = result["targets"]
    rho = result["rho"]
    dt = result["dt"]

    x = X[0, :]
    y = X[1, :]
    N = len(x)

    frames = []

    for k in range(N):
        fig, ax = plt.subplots(figsize=(6, 6))

        # plot targets
        theta = np.linspace(0, 2*np.pi, 200)
        for tx, ty in targets:
            ax.plot(tx, ty, 'rx')
            cx = tx + rho * np.cos(theta)
            cy = ty + rho * np.sin(theta)
            ax.plot(cx, cy, 'r--')

        # trajectory so far
        ax.plot(x[:k+1], y[:k+1], 'b-', linewidth=2)
        ax.plot(x[k], y[k], 'bo')

        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_aspect('equal')
        ax.set_title(f"t = {k*dt:.2f} s")
        ax.grid(True)

        # convert figure → image
        fig.canvas.draw()
        image = np.asarray(fig.canvas.buffer_rgba())
        image = image[:, :, :3]  # drop alpha channel
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))

        frames.append(image)
        plt.close(fig)

    fps = max(5, int(round(1.0 / dt)))

    imageio.mimsave("trajectory.mp4", frames, fps=30)

    print(f"Saved trajectory.mp4 (fps={fps})")

def solve_time_optimal_scan():
    # ============================================================
    # Problem setup
    # ============================================================
    # State: [x, y, vx, vy]
    # Control: [ax, ay]
    #
    # Dynamics:
    #   x_dot  = vx
    #   y_dot  = vy
    #   vx_dot = ax
    #   vy_dot = ay
    #
    # Objective:
    #   minimize total time T
    #
    # Measurement requirement:
    #   for each target, trajectory must stay inside a circle of
    #   radius rho for a contiguous block of nodes
    #
    # ============================================================

    # Number of intervals / nodes
    N = 121  # number of nodes
    n_intervals = N - 1

    # Stage limits
    a_max = 1.5      # max acceleration magnitude per axis
    v_max = 3.0      # optional velocity bound

    # Detection region
    rho = 0.18
    T_int = 2.8    # required integration time inside each target circle

    # Four 2D measurement points (fixed visitation order)
    targets = np.array([
        [ 1.0,  1.0],
        [-1.0,  1.0],
        [-1.0, -1.0],
        [ 1.0, -1.0]
    ], dtype=float)

    n_targets = targets.shape[0]

    # Initial state values
    x0 = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)

    # Final state preference: 
    # You can either leave final velocity free, or softly encourage
    # it to be small. Here we softly encourage a small final velocity.
    final_vel_weight = 1e-3

    # ------------------------------------------------------------
    # Dwell-block assignment
    # ------------------------------------------------------------
    # We assign each target a contiguous block of nodes where the
    # trajectory must be inside that target's detection circle.
    #
    # The blocks are fixed in normalized horizon position. Since T is
    # variable, the actual duration of each block equals:
    #
    #   block_duration = T * (block_length_intervals / n_intervals)
    #
    # We enforce:
    #
    #   block_duration >= T_int
    #
    # so the solution cannot shrink T below what the dwell requirement allows.
    #
    # You can tune these blocks later.
    #
    dwell_nodes = 8  # contiguous nodes in each target circle
    # Start indices for each target block
    # Must leave room for dwell_nodes each
    block_starts = [18, 45, 72, 99]

    if len(block_starts) != n_targets:
        raise ValueError("block_starts must have one entry per target.")

    for s in block_starts:
        if s < 0 or s + dwell_nodes > N:
            raise ValueError("A dwell block is out of bounds.")

    # ============================================================
    # Optimization model
    # ============================================================
    opti = ca.Opti()

    # Decision variables
    X = opti.variable(4, N)           # states over nodes
    U = opti.variable(2, n_intervals) # controls over intervals
    T = opti.variable()               # total time

    # Convenience slices
    x = X[0, :]
    y = X[1, :]
    vx = X[2, :]
    vy = X[3, :]

    ax = U[0, :]
    ay = U[1, :]

    # Time step
    dt = T / n_intervals

    # ------------------------------------------------------------
    # Constraints: total time positivity
    # ------------------------------------------------------------
    opti.subject_to(T >= 0.05)

    # ------------------------------------------------------------
    # Initial condition
    # ------------------------------------------------------------
    opti.subject_to(X[:, 0] == x0)

    opti.subject_to(x[-1] == x0[0])
    opti.subject_to(y[-1] == x0[1])

    opti.subject_to(vx[-1] == x0[2])
    opti.subject_to(vy[-1] == x0[3])

    # ------------------------------------------------------------
    # Dynamics (forward Euler)
    # ------------------------------------------------------------
    for k in range(n_intervals):
        x_next = x[k]  + dt * vx[k]
        y_next = y[k]  + dt * vy[k]
        vx_next = vx[k] + dt * ax[k]
        vy_next = vy[k] + dt * ay[k]

        opti.subject_to(X[0, k + 1] == x_next)
        opti.subject_to(X[1, k + 1] == y_next)
        opti.subject_to(X[2, k + 1] == vx_next)
        opti.subject_to(X[3, k + 1] == vy_next)

    # ------------------------------------------------------------
    # Input and velocity bounds
    # ------------------------------------------------------------
    opti.subject_to(opti.bounded(-a_max, ax, a_max))
    opti.subject_to(opti.bounded(-a_max, ay, a_max))
    opti.subject_to(opti.bounded(-v_max, vx, v_max))
    opti.subject_to(opti.bounded(-v_max, vy, v_max))

    # ------------------------------------------------------------
    # Dwell constraints: each block must lie inside target circle
    # ------------------------------------------------------------
    block_fraction = (dwell_nodes - 1) / n_intervals
    # Actual time covered by a block is approximately:
    # T * (dwell_nodes - 1) / n_intervals
    opti.subject_to(T * block_fraction >= T_int)

    for i, (tx, ty) in enumerate(targets):
        s = block_starts[i]
        e = s + dwell_nodes
        for k in range(s, e):
            dx = x[k] - tx
            dy = y[k] - ty
            opti.subject_to(dx * dx + dy * dy <= rho * rho)

    # ------------------------------------------------------------
    # Optional ordering encouragement:
    # ensure the path reaches later targets later in the horizon
    # via soft geometry. Since the dwell blocks are already ordered,
    # that essentially fixes the visit order.
    # ------------------------------------------------------------

    # ------------------------------------------------------------
    # Objective:
    # minimize total time with tiny terminal-velocity regularization
    # and tiny control regularization for numerical stability
    # ------------------------------------------------------------
    control_reg = 1e-5 * ca.sumsqr(U)
    terminal_reg = final_vel_weight * (vx[-1] ** 2 + vy[-1] ** 2)
    opti.minimize(T + control_reg + terminal_reg)

    # ============================================================
    # Initial guess
    # ============================================================
    # Build a rough piecewise-linear position guess through the targets
    # in the required order, with zero initial/final velocity guesses.
    path_points = np.vstack([x0[:2], targets, targets[-1:]])
    guess_xy = np.zeros((2, N))

    # Interpolate over the full horizon
    key_indices = np.linspace(0, N - 1, path_points.shape[0]).astype(int)
    key_indices[-1] = N - 1

    for seg in range(len(key_indices) - 1):
        k0 = key_indices[seg]
        k1 = key_indices[seg + 1]
        p0 = path_points[seg]
        p1 = path_points[seg + 1]
        if k1 == k0:
            guess_xy[:, k0] = p0
            continue
        for k in range(k0, k1 + 1):
            alpha = (k - k0) / (k1 - k0)
            guess_xy[:, k] = (1.0 - alpha) * p0 + alpha * p1

    guess_v = np.zeros((2, N))
    guess_u = np.zeros((2, n_intervals))

    opti.set_initial(X[0, :], guess_xy[0, :])
    opti.set_initial(X[1, :], guess_xy[1, :])
    opti.set_initial(X[2, :], guess_v[0, :])
    opti.set_initial(X[3, :], guess_v[1, :])
    opti.set_initial(U, guess_u)
    opti.set_initial(T, 4.0)

    # ============================================================
    # Solver
    # ============================================================
    p_opts = {"expand": True}
    s_opts = {
        "max_iter": 5000,
        "print_level": 5,
        "tol": 1e-6
    }
    opti.solver("ipopt", p_opts, s_opts)

    try:
        sol = opti.solve()
    except RuntimeError as exc:
        print("Solver failed:", exc)
        # Dump debug values if needed
        print("Current T guess:", opti.debug.value(T))
        raise

    # Extract solution
    X_sol = sol.value(X)
    U_sol = sol.value(U)
    T_sol = float(sol.value(T))
    dt_sol = T_sol / n_intervals

    print("=" * 60)
    print("Optimal solution found")
    print(f"Total time T*: {T_sol:.4f} s")
    print(f"dt:            {dt_sol:.6f} s")
    print(f"Block duration: {T_sol * block_fraction:.4f} s")
    print("=" * 60)

    return {
        "X": X_sol,
        "U": U_sol,
        "T": T_sol,
        "dt": dt_sol,
        "targets": targets,
        "rho": rho,
        "T_int": T_int,
        "block_starts": block_starts,
        "dwell_nodes": dwell_nodes,
        "a_max": a_max,
        "v_max": v_max,
        "x0": x0
    }


def compute_stop_go_baseline(targets, x0, a_max, T_int):
    """
    Very simple baseline:
    - move point-to-point between positions
    - assume start/end at rest for each segment
    - 1D minimum-time rest-to-rest formula applied to Euclidean distance
      using a crude surrogate:
          t_move = 2 * sqrt(distance / a_max)
    - add dwell time at each point

    This is not exact for the 2D bounded-per-axis model, but it gives
    a reasonable naive comparison.
    """
    pts = [x0[:2]] + [p for p in targets]
    total = 0.0
    for i in range(len(pts) - 1):
        d = np.linalg.norm(np.array(pts[i + 1]) - np.array(pts[i]))
        t_move = 2.0 * np.sqrt(max(d, 1e-9) / a_max)
        total += t_move
        total += T_int
    return total


def plot_results(result):
    X = result["X"]
    U = result["U"]
    T = result["T"]
    dt = result["dt"]
    targets = result["targets"]
    rho = result["rho"]
    block_starts = result["block_starts"]
    dwell_nodes = result["dwell_nodes"]
    x0 = result["x0"]

    N = X.shape[1]
    t_state = np.linspace(0.0, T, N)
    t_ctrl = np.linspace(0.0, T - dt, U.shape[1])

    x = X[0, :]
    y = X[1, :]
    vx = X[2, :]
    vy = X[3, :]
    ax = U[0, :]
    ay = U[1, :]

    # ------------------------------------------------------------
    # Trajectory plot
    # ------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(8, 8))
    ax1.plot(x, y, linewidth=2, label="Optimal trajectory")
    ax1.plot(x0[0], x0[1], "o", markersize=8, label="Start")

    # Draw targets and detection circles
    theta = np.linspace(0, 2 * np.pi, 200)
    for i, (tx, ty) in enumerate(targets):
        ax1.plot(tx, ty, "x", markersize=10, label=f"Target {i+1}" if i == 0 else None)
        cx = tx + rho * np.cos(theta)
        cy = ty + rho * np.sin(theta)
        ax1.plot(cx, cy, linestyle="--", linewidth=1)

        # Mark the dwell block segment on the path
        s = block_starts[i]
        e = s + dwell_nodes
        ax1.plot(x[s:e], y[s:e], linewidth=4)

    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_title("2D Time-Optimal Scan Trajectory")
    ax1.grid(True)
    ax1.legend()

    # ------------------------------------------------------------
    # Velocity plot
    # ------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(t_state, vx, label="vx")
    ax2.plot(t_state, vy, label="vy")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Velocity")
    ax2.set_title("Velocity vs Time")
    ax2.grid(True)
    ax2.legend()

    # ------------------------------------------------------------
    # Control plot
    # ------------------------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    ax3.step(t_ctrl, ax, where="post", label="ax")
    ax3.step(t_ctrl, ay, where="post", label="ay")
    ax3.set_xlabel("Time [s]")
    ax3.set_ylabel("Acceleration")
    ax3.set_title("Control vs Time")
    ax3.grid(True)
    ax3.legend()

    # ------------------------------------------------------------
    # Distance-to-target plots
    # ------------------------------------------------------------
    fig4, ax4 = plt.subplots(figsize=(10, 5))
    for i, (tx, ty) in enumerate(targets):
        dist = np.sqrt((x - tx) ** 2 + (y - ty) ** 2)
        ax4.plot(t_state, dist, label=f"dist to target {i+1}")
    ax4.axhline(rho, linestyle="--", linewidth=1, label="rho")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Distance")
    ax4.set_title("Distance to Each Target")
    ax4.grid(True)
    ax4.legend()

    plt.tight_layout()
    plt.savefig("trajectory.png")
    plt.savefig("velocity.png")
    plt.savefig("control.png")

if __name__ == "__main__":
    result = solve_time_optimal_scan()

    baseline_time = compute_stop_go_baseline(
        targets=result["targets"],
        x0=result["x0"],
        a_max=result["a_max"],
        T_int=result["T_int"]
    )

    print(f"Naive stop-and-go baseline time: {baseline_time:.4f} s")
    print(f"Optimized scan time:             {result['T']:.4f} s")
    print(f"Time improvement:               {baseline_time - result['T']:.4f} s")

    plot_results(result)
    save_video(result)