import numpy as np
import casadi as ca
import matplotlib
# matplotlib.use('Agg')

matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation


def save_video(result, filename="trajectory_3d.mp4"):
    X = result["X"]
    targets = result["targets"]
    rho = result["rho"]
    dt = result["dt"]

    x = X[0, :]
    y = X[1, :]
    z = X[2, :]
    N = len(x)

    frames = []

    # sphere wireframe for target dwell region
    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 16)

    for k in range(N):
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection='3d')

        # plot targets and dwell spheres
        for i, (tx, ty, tz) in enumerate(targets):
            ax.scatter(tx, ty, tz, marker='x', s=80)
            xs = tx + rho * np.outer(np.cos(u), np.sin(v))
            ys = ty + rho * np.outer(np.sin(u), np.sin(v))
            zs = tz + rho * np.outer(np.ones(np.size(u)), np.cos(v))
            ax.plot_wireframe(xs, ys, zs, rstride=2, cstride=2, alpha=0.25)

        # trajectory so far
        ax.plot(x[:k+1], y[:k+1], z[:k+1], linewidth=2)
        ax.scatter(x[k], y[k], z[k], s=50)

        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2.5, 2.5)
        ax.set_zlim(-2.5, 2.5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title(f"3D Time-Optimal Scan, t = {k * dt:.2f} s")
        ax.grid(True)

        fig.canvas.draw()
        image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(image)
        plt.close(fig)

    fps = max(5, int(round(1.0 / dt)))
    imageio.mimsave(filename, frames, fps=min(30, fps))
    print(f"Saved {filename} (fps={min(30, fps)})")


def animate_3d(result):
    X = result["X"]
    targets = result["targets"]

    x = X[0, :]
    y = X[1, :]
    z = X[2, :]
    N = len(x)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')

    # plot targets
    for tx, ty, tz in targets:
        ax.scatter(tx, ty, tz, marker='x', s=80)

    traj_line, = ax.plot([], [], [], linewidth=2)
    point, = ax.plot([], [], [], 'o')

    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_zlim(-2.5, 2.5)

    ax.set_title("Interactive 3D Trajectory")

    def update(k):
        traj_line.set_data(x[:k], y[:k])
        traj_line.set_3d_properties(z[:k])

        point.set_data([x[k]], [y[k]])
        point.set_3d_properties([z[k]])

        # # optional: rotate camera
        # ax.view_init(elev=30, azim=0.5 * k)

        return traj_line, point

    anim = FuncAnimation(fig, update, frames=N, interval=30)

    plt.show()

def solve_time_optimal_scan_3d():
    # ============================================================
    # Problem setup
    # ============================================================
    # State:   [x, y, z, vx, vy, vz]
    # Control: [ax, ay, az]
    #
    # Dynamics:
    #   x_dot  = vx
    #   y_dot  = vy
    #   z_dot  = vz
    #   vx_dot = ax
    #   vy_dot = ay
    #   vz_dot = az
    #
    # Objective:
    #   minimize total time T
    #
    # Measurement requirement:
    #   for each target, trajectory must stay inside a sphere of
    #   radius rho for a contiguous block of nodes
    # ============================================================

    # Number of nodes
    N = 181
    n_intervals = N - 1

    # Limits
    a_max = 1.5
    v_max = 3.0

    # Detection region
    rho = 0.18
    T_int = 1.4

    # Six 3D measurement points (fixed visitation order)
    targets = np.array([
        [ 1.0,  1.0,  1.0],
        [-1.0,  1.0,  1.0],
        [-1.0, -1.0,  1.0],
        [ 1.0, -1.0,  1.0],
        [ 0.0,  0.0, -1.0],
        [ 0.0,  0.0,  1.5]
    ], dtype=float)

    n_targets = targets.shape[0]

    # Initial state
    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

    # Small terminal regularization
    final_vel_weight = 1e-3

    # ------------------------------------------------------------
    # Dwell-block assignment
    # ------------------------------------------------------------
    dwell_nodes = 10
    block_starts = [20, 48, 76, 104, 132, 160]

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
    X = opti.variable(6, N)
    U = opti.variable(3, n_intervals)
    T = opti.variable()

    # State slices
    x = X[0, :]
    y = X[1, :]
    z = X[2, :]
    vx = X[3, :]
    vy = X[4, :]
    vz = X[5, :]

    # Control slices
    ax = U[0, :]
    ay = U[1, :]
    az = U[2, :]

    # Time step
    dt = T / n_intervals

    # ------------------------------------------------------------
    # Constraints: time positivity
    # ------------------------------------------------------------
    opti.subject_to(T >= 0.05)

    # ------------------------------------------------------------
    # Initial condition
    # ------------------------------------------------------------
    opti.subject_to(X[:, 0] == x0)

    # Final condition: return to origin and rest
    opti.subject_to(x[-1] == x0[0])
    opti.subject_to(y[-1] == x0[1])
    opti.subject_to(z[-1] == x0[2])
    opti.subject_to(vx[-1] == x0[3])
    opti.subject_to(vy[-1] == x0[4])
    opti.subject_to(vz[-1] == x0[5])

    # ------------------------------------------------------------
    # Dynamics (forward Euler)
    # ------------------------------------------------------------
    for k in range(n_intervals):
        x_next = x[k] + dt * vx[k]
        y_next = y[k] + dt * vy[k]
        z_next = z[k] + dt * vz[k]

        vx_next = vx[k] + dt * ax[k]
        vy_next = vy[k] + dt * ay[k]
        vz_next = vz[k] + dt * az[k]

        opti.subject_to(X[0, k + 1] == x_next)
        opti.subject_to(X[1, k + 1] == y_next)
        opti.subject_to(X[2, k + 1] == z_next)
        opti.subject_to(X[3, k + 1] == vx_next)
        opti.subject_to(X[4, k + 1] == vy_next)
        opti.subject_to(X[5, k + 1] == vz_next)

    # ------------------------------------------------------------
    # Input and velocity bounds
    # ------------------------------------------------------------
    opti.subject_to(opti.bounded(-a_max, ax, a_max))
    opti.subject_to(opti.bounded(-a_max, ay, a_max))
    opti.subject_to(opti.bounded(-a_max, az, a_max))

    opti.subject_to(opti.bounded(-v_max, vx, v_max))
    opti.subject_to(opti.bounded(-v_max, vy, v_max))
    opti.subject_to(opti.bounded(-v_max, vz, v_max))

    # ------------------------------------------------------------
    # Dwell constraints: each block must lie inside target sphere
    # ------------------------------------------------------------
    block_fraction = (dwell_nodes - 1) / n_intervals
    opti.subject_to(T * block_fraction >= T_int)

    for i, (tx, ty, tz) in enumerate(targets):
        s = block_starts[i]
        e = s + dwell_nodes
        for k in range(s, e):
            dx = x[k] - tx
            dy = y[k] - ty
            dz = z[k] - tz
            opti.subject_to(dx * dx + dy * dy + dz * dz <= rho * rho)

    # ------------------------------------------------------------
    # Objective
    # ------------------------------------------------------------
    control_reg = 1e-5 * ca.sumsqr(U)
    terminal_reg = final_vel_weight * (vx[-1] ** 2 + vy[-1] ** 2 + vz[-1] ** 2)
    opti.minimize(T + control_reg + terminal_reg)

    # ============================================================
    # Initial guess
    # ============================================================
    # crude piecewise-linear guess through all targets then home
    path_points = np.vstack([x0[:3], targets, x0[:3]])
    guess_xyz = np.zeros((3, N))

    key_indices = np.linspace(0, N - 1, path_points.shape[0]).astype(int)
    key_indices[-1] = N - 1

    for seg in range(len(key_indices) - 1):
        k0 = key_indices[seg]
        k1 = key_indices[seg + 1]
        p0 = path_points[seg]
        p1 = path_points[seg + 1]

        if k1 == k0:
            guess_xyz[:, k0] = p0
            continue

        for k in range(k0, k1 + 1):
            alpha = (k - k0) / (k1 - k0)
            guess_xyz[:, k] = (1.0 - alpha) * p0 + alpha * p1

    guess_v = np.zeros((3, N))
    guess_u = np.zeros((3, n_intervals))

    opti.set_initial(X[0, :], guess_xyz[0, :])
    opti.set_initial(X[1, :], guess_xyz[1, :])
    opti.set_initial(X[2, :], guess_xyz[2, :])
    opti.set_initial(X[3, :], guess_v[0, :])
    opti.set_initial(X[4, :], guess_v[1, :])
    opti.set_initial(X[5, :], guess_v[2, :])

    opti.set_initial(U, guess_u)
    opti.set_initial(T, 10.0)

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
        print("Current T guess:", opti.debug.value(T))
        raise

    # Extract solution
    X_sol = sol.value(X)
    U_sol = sol.value(U)
    T_sol = float(sol.value(T))
    dt_sol = T_sol / n_intervals

    print("=" * 60)
    print("Optimal 3D solution found")
    print(f"Total time T*:  {T_sol:.4f} s")
    print(f"dt:             {dt_sol:.6f} s")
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


def compute_stop_go_baseline_3d(targets, x0, a_max, T_int):
    """
    Very simple naive baseline:
    - move point-to-point, rest-to-rest approximation
    - Euclidean distance in 3D
    - add dwell time at each point
    """
    pts = [x0[:3]] + [p for p in targets] + [x0[:3]]
    total = 0.0

    for i in range(len(pts) - 1):
        d = np.linalg.norm(np.array(pts[i + 1]) - np.array(pts[i]))
        t_move = 2.0 * np.sqrt(max(d, 1e-9) / a_max)
        total += t_move
        if i < len(pts) - 2:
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
    z = X[2, :]
    vx = X[3, :]
    vy = X[4, :]
    vz = X[5, :]
    axu = U[0, :]
    ayu = U[1, :]
    azu = U[2, :]

    # ------------------------------------------------------------
    # 3D trajectory plot
    # ------------------------------------------------------------
    fig1 = plt.figure(figsize=(9, 8))
    ax1 = fig1.add_subplot(111, projection='3d')

    ax1.plot(x, y, z, linewidth=2, label="Optimal trajectory")
    ax1.scatter(x0[0], x0[1], x0[2], s=80, label="Start / End")

    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 16)

    for i, (tx, ty, tz) in enumerate(targets):
        ax1.scatter(tx, ty, tz, marker='x', s=80, label=f"Target {i+1}")

        xs = tx + rho * np.outer(np.cos(u), np.sin(v))
        ys = ty + rho * np.outer(np.sin(u), np.sin(v))
        zs = tz + rho * np.outer(np.ones(np.size(u)), np.cos(v))
        ax1.plot_wireframe(xs, ys, zs, rstride=2, cstride=2, alpha=0.2)

        s = block_starts[i]
        e = s + dwell_nodes
        ax1.plot(x[s:e], y[s:e], z[s:e], linewidth=4)

    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("z")
    ax1.set_title("3D Time-Optimal Scan Trajectory")
    ax1.set_xlim(-2.5, 2.5)
    ax1.set_ylim(-2.5, 2.5)
    ax1.set_zlim(-2.5, 2.5)
    ax1.grid(True)

    # ------------------------------------------------------------
    # Velocity plot
    # ------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(t_state, vx, label="vx")
    ax2.plot(t_state, vy, label="vy")
    ax2.plot(t_state, vz, label="vz")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Velocity")
    ax2.set_title("Velocity vs Time")
    ax2.grid(True)
    ax2.legend()

    # ------------------------------------------------------------
    # Control plot
    # ------------------------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    ax3.step(t_ctrl, axu, where="post", label="ax")
    ax3.step(t_ctrl, ayu, where="post", label="ay")
    ax3.step(t_ctrl, azu, where="post", label="az")
    ax3.set_xlabel("Time [s]")
    ax3.set_ylabel("Acceleration")
    ax3.set_title("Control vs Time")
    ax3.grid(True)
    ax3.legend()

    # ------------------------------------------------------------
    # Distance-to-target plots
    # ------------------------------------------------------------
    fig4, ax4 = plt.subplots(figsize=(10, 5))
    for i, (tx, ty, tz) in enumerate(targets):
        dist = np.sqrt((x - tx) ** 2 + (y - ty) ** 2 + (z - tz) ** 2)
        ax4.plot(t_state, dist, label=f"dist to target {i+1}")

    ax4.axhline(rho, linestyle="--", linewidth=1, label="rho")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Distance")
    ax4.set_title("Distance to Each Target")
    ax4.grid(True)
    ax4.legend()

    fig1.tight_layout()
    fig2.tight_layout()
    fig3.tight_layout()
    fig4.tight_layout()

    fig1.savefig("trajectory_3d.png", dpi=200)
    fig2.savefig("velocity_3d.png", dpi=200)
    fig3.savefig("control_3d.png", dpi=200)
    fig4.savefig("distance_3d.png", dpi=200)

    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)
    plt.close(fig4)


if __name__ == "__main__":
    result = solve_time_optimal_scan_3d()

    baseline_time = compute_stop_go_baseline_3d(
        targets=result["targets"],
        x0=result["x0"],
        a_max=result["a_max"],
        T_int=result["T_int"]
    )

    print(f"Naive stop-and-go baseline time: {baseline_time:.4f} s")
    print(f"Optimized scan time:             {result['T']:.4f} s")
    print(f"Time improvement:               {baseline_time - result['T']:.4f} s")

    plot_results(result)
    animate_3d(result)     # interactive animation