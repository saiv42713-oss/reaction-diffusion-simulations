"""
A faster version of run_coupled_hex from simulation_2D.py, for the one case the classifier uses: the activator acts only
on touching cells (juxtacrine), with no random firing and no noise. Every other case is passed on to the lab's own code.

It is the same model with the same steps. The additions and multiplications are done in the same order as the lab's code,
so the results are bit identical (regression_check.py tests this). It is faster for three reasons:
  1. The grid has a border of zeros around it, so each of the 6 neighbours is a shifted slice of the whole grid.
     The lab's code looks up every neighbour of every cell through index arrays, which is slower.
  2. All results are written into arrays that already exist, so no memory is requested during a step.
  3. The run ends at the last step that can still be saved, because later steps are never returned.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from finding_steady_states import fast_stable_steady_state, find_unstable_fixed_point
from simulation_2D import initialize_fields_2d
from simulation_2D import run_coupled_hex as _lab_run_coupled_hex

# (row, column) shifts to the 6 neighbours. Source: simulation_2D.py, same order, because the order changes the rounding.
_EVEN_OFFSETS = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0), (1, 1)]
_ODD_OFFSETS = [(-1, -1), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 0)]

_COUNT_CACHE: dict[tuple[int, int], np.ndarray] = {}   # neighbour counts already worked out, one entry per grid size


def _slot_views(P: np.ndarray, Ny: int, Nx: int):
    """In: an array P with a border of zeros, and the grid size without the border.
    Out: the 6 shifted slices for even rows and the 6 for odd rows. They are views, so they follow changes in P."""
    even = [P[1 + dr: 1 + dr + Ny: 2, 1 + dc: 1 + dc + Nx] for dr, dc in _EVEN_OFFSETS]
    odd = [P[2 + dr: 1 + dr + Ny: 2, 1 + dc: 1 + dc + Nx] for dr, dc in _ODD_OFFSETS]
    return even, odd


def _neighbour_sum(even, odd, out: np.ndarray) -> np.ndarray:
    """In: the slices from _slot_views and an array to write into.
    Out: that array, holding the sum of the 6 neighbours of each cell."""
    for views, o in ((even, out[0::2]), (odd, out[1::2])):
        np.add(views[0], views[1], out=o)
        for v in views[2:]:
            np.add(o, v, out=o)
    return out


def neighbour_count(Ny: int, Nx: int) -> np.ndarray:
    """In: the grid size.
    Out: how many neighbours each cell has (6 inside, fewer at the edge). Read only, worked out once per size."""
    key = (int(Ny), int(Nx))
    if key not in _COUNT_CACHE:
        # Put a 1 in every real cell and 0 in the border. The sum over neighbours is then the number of real neighbours.
        P = np.zeros((Ny + 2, Nx + 2))
        P[1:-1, 1:-1] = 1.0
        cnt = _neighbour_sum(*_slot_views(P, Ny, Nx), np.empty((Ny, Nx)))
        cnt.setflags(write=False)
        _COUNT_CACHE[key] = cnt
    return _COUNT_CACHE[key]


class HexJuxtacrineStepper:
    """In: the starting fields, dt, dx and the circuit parameters.
    Out: an object whose A and I are the current fields. Each call of step() moves them forward by dt."""

    def __init__(self, activator: np.ndarray, inhibitor: np.ndarray, dt: float, dx: float, p: Mapping[str, float]):
        """In: the starting fields, dt, dx and the circuit parameters.
        Out: nothing. Stores the fields with their border and makes the work arrays."""
        Ny, Nx = activator.shape
        self.Ny, self.Nx = Ny, Nx
        self.PA = np.zeros((Ny + 2, Nx + 2))
        self.PI = np.zeros((Ny + 2, Nx + 2))
        self.A = self.PA[1:-1, 1:-1]          # views of the inside of PA and PI: these are the real cells
        self.I = self.PI[1:-1, 1:-1]
        self.A[...] = activator
        self.I[...] = inhibitor
        self._act_views = _slot_views(self.PA, Ny, Nx)
        self._inh_views = _slot_views(self.PI, Ny, Nx)
        self.count = neighbour_count(Ny, Nx)
        self.dt = dt
        self.ka, self.ki = p["act_half_sat"], p["inh_half_sat"]
        self.n, self.m = p["act_hill_coeff"], p["inh_hill_coeff"]
        self.basal = p["basal_prod"]
        self.ba, self.da = p["act_prod_rate"], p["act_decay_rate"]
        self.bi, self.db = p["inh_prod_rate"], p["inh_decay_rate"]
        self.coef_i = p["inh_diffusion"] * dt / dx**2
        # Work arrays, reused in every step.
        shape = (Ny, Nx)
        self.s_act, self.s_inh = np.empty(shape), np.empty(shape)
        self.at, self.it = np.empty(shape), np.empty(shape)
        self.t1, self.t2 = np.empty(shape), np.empty(shape)
        self.ra, self.ri = np.empty(shape), np.empty(shape)
        self.den = np.empty(shape)
        self.pos, self.notpos = np.empty(shape, dtype=bool), np.empty(shape, dtype=bool)

    def _hill_term(self, signal, half_sat, power, out):
        """In: a signal, its half saturation level, its Hill power, and an array to write into.
        Out: that array, holding (signal / half_sat) ** power, or 0 where the signal is not positive."""
        np.divide(signal, half_sat, out=out)
        np.power(out, power, out=out)
        np.greater(signal, 0, out=self.pos)
        np.logical_not(self.pos, out=self.notpos)
        np.copyto(out, 0.0, where=self.notpos)
        return out

    def step(self):
        """In: nothing, it uses the stored fields.
        Out: nothing, A and I are moved forward by one time step dt."""
        A, I, dt = self.A, self.I, self.dt
        # Each cell senses the mean activator of its neighbours.
        act_signal = _neighbour_sum(*self._act_views, self.s_act)
        np.divide(act_signal, self.count, out=act_signal)
        s_inh = _neighbour_sum(*self._inh_views, self.s_inh)      # needed for the diffusion further down
        # hill = (at + basal) / (at + it + 1 + basal)
        at = self._hill_term(act_signal, self.ka, self.n, self.at)
        it = self._hill_term(I, self.ki, self.m, self.it)
        den = self.den
        np.add(at, it, out=den)
        np.add(den, 1.0, out=den)
        np.add(den, self.basal, out=den)
        hill = np.add(at, self.basal, out=self.t1)
        np.divide(hill, den, out=hill)
        # ra = dt * (ba * hill - da * A)   and   ri = dt * (bi * hill - db * I)
        ra, ri, t2 = self.ra, self.ri, self.t2
        np.multiply(hill, self.ba, out=ra)
        np.multiply(A, self.da, out=t2)
        np.subtract(ra, t2, out=ra)
        np.multiply(ra, dt, out=ra)
        np.multiply(hill, self.bi, out=ri)
        np.multiply(I, self.db, out=t2)
        np.subtract(ri, t2, out=ri)
        np.multiply(ri, dt, out=ri)
        # Diffusion of the inhibitor: coef_i * (sum of neighbours - count * I)
        np.multiply(self.count, I, out=t2)
        np.subtract(s_inh, t2, out=s_inh)
        np.multiply(s_inh, self.coef_i, out=s_inh)
        # Add the changes. The lab's code also adds a zero activator diffusion, so we do the same.
        np.add(A, ra, out=A)
        np.add(A, 0.0, out=A)
        np.add(I, ri, out=I)
        np.add(I, s_inh, out=I)


def handles(steps, dt, activator_type="juxtacrine", save_every=10, nucleation_rate=0.0, noise_amplitude=0.0, **_):
    """In: the settings of a run.
    Out: True if this file can simulate it, False if the lab's code must do it."""
    return (activator_type == "juxtacrine" and not nucleation_rate * dt > 0.0 and not noise_amplitude > 0.0
            and steps > 0 and save_every > 0)


def run_coupled_hex_fast(
    Ny: int,
    Nx: int,
    steps: int,
    dt: float,
    dx: float,
    p: Mapping[str, float],
    stopping_threshold: float,
    min_steps: int,
    init_mode: str = "spike_steady_state",
    activator_type: str = "juxtacrine",
    n_points: int = 10,
    spike_value: float = 5.0,
    save_every: int = 10,
    nucleation_rate: float = 0.0,
    noise_amplitude: float = 0.0,
    set_peak_height: float = 25.0,
):
    """In: the same arguments and defaults as simulation_2D.run_coupled_hex.
    Out: the same five return values, and the same printed line."""
    if not handles(steps, dt, activator_type=activator_type, save_every=save_every,
                   nucleation_rate=nucleation_rate, noise_amplitude=noise_amplitude):
        return _lab_run_coupled_hex(Ny, Nx, steps, dt, dx, p, stopping_threshold, min_steps, init_mode=init_mode,
                                    activator_type=activator_type, n_points=n_points, spike_value=spike_value,
                                    save_every=save_every, nucleation_rate=nucleation_rate,
                                    noise_amplitude=noise_amplitude, set_peak_height=set_peak_height)

    result, message = run_coupled_hex_fast_quiet(
        Ny, Nx, steps, dt, dx, p, stopping_threshold, min_steps, init_mode=init_mode, n_points=n_points,
        spike_value=spike_value, save_every=save_every, set_peak_height=set_peak_height)
    print(message)
    return result


def run_coupled_hex_fast_quiet(
    Ny, Nx, steps, dt, dx, p, stopping_threshold, min_steps, init_mode="spike_steady_state",
    activator_type="juxtacrine", n_points=10, spike_value=5.0, save_every=10, nucleation_rate=0.0,
    noise_amplitude=0.0, set_peak_height=25.0,
):
    """In: the same arguments as run_coupled_hex_fast, but only cases where handles() is True.
    Out: (the five return values, the line to print). Nothing is printed, so two runs can go at once."""
    if not handles(steps, dt, activator_type=activator_type, save_every=save_every,
                   nucleation_rate=nucleation_rate, noise_amplitude=noise_amplitude):
        raise ValueError("run_coupled_hex_fast_quiet only covers juxtacrine runs without nucleation or noise")

    # Set-up, copied from simulation_2D.run_coupled_hex so that the starting fields are exactly the same.
    try:
        a_ss, i_ss, _ = fast_stable_steady_state(p, activator_type, tol=5e-4, max_newton=12)
    except Exception:
        a_ss = i_ss = 0.0

    if not (a_ss > 0.0 and i_ss > 0.0 and np.isfinite(a_ss) and np.isfinite(i_ss)):
        a_ss = i_ss = float(spike_value)
    if p.get("use_unstable_fp", False):
        try:
            a_ss, i_ss, _ = find_unstable_fixed_point(p, activator_type, tol=5e-4, max_newton=12)
        except Exception:
            pass
        if not (a_ss > 0.0 and i_ss > 0.0 and np.isfinite(a_ss) and np.isfinite(i_ss)):
            a_ss = i_ss = float(spike_value)
    init_seed = 2                                # source: simulation_2D.py
    init_rng = np.random.default_rng(init_seed)
    spike_indices = None

    if init_mode == "activator_random_spikes":
        max_points = Ny * Nx
        if n_points > max_points:
            raise ValueError(f"n_points={n_points} is larger than the grid size Ny*Nx={max_points}.")
        spike_indices = init_rng.choice(max_points, size=n_points, replace=False)

    activator, inhibitor = initialize_fields_2d(
        Ny, Nx, init_mode, spike_value,
        spike_value_a=float(a_ss), spike_value_i=float(i_ss),
        n_points=n_points, spike_indices=spike_indices, set_peak_height=set_peak_height,
    )

    stepper = HexJuxtacrineStepper(activator, inhibitor, dt, dx, p)
    A, I = stepper.A, stepper.I
    activator_history = [activator.copy()]
    inhibitor_history = [inhibitor.copy()]
    diff = 0.0
    last_save = ((steps - 1) // save_every) * save_every      # steps after this one are never saved, so we skip them
    for step in range(last_save + 1):
        stepper.step()
        if step % save_every == 0:
            # Copy first, then subtract. numpy then adds up the cells in the same order as in the lab's code.
            snap_a, snap_i = A.copy(), I.copy()
            diff = (
                np.sum(np.abs(snap_a - activator_history[-1]))
                + np.sum(np.abs(snap_i - inhibitor_history[-1]))
            )
            activator_history.append(snap_a)
            inhibitor_history.append(snap_i)

            if step > min_steps and diff / (2 * Ny * Nx) < stopping_threshold:
                break
    else:                                        # the loop was never broken, so the run hit the step cap
        step = steps - 1

    message = (
        f"Stopped at step {step}, "
        f"total average difference per tile over {save_every} steps = "
        f"{diff / (2 * Ny * Nx):.2e}"
    )
    return (activator_history, inhibitor_history, step, a_ss, i_ss), message
