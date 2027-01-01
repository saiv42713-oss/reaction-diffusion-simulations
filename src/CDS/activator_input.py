import numpy as np


def activator_random_spikes(Ny, Nx, n_points, set_peak_height, spike_indices=None):
    """
    Place n_points activator spikes at random grid cells, each set to
    set_peak_height. The inhibitor is left at zero, as in the original
    inline code of initialize_fields_2d().

    If spike_indices is given, those cells are used and nothing is drawn
    here. The caller draws them with a seeded generator, so that a run can
    be repeated.

    Parameters
    ----------
    Ny, Nx : int
        Grid dimensions.
    n_points : int
        Number of spikes to place.
    set_peak_height : float
        Value assigned to activator at each spike location.
    spike_indices : np.ndarray, optional
        Preselected linear indices for spike placement.

    Returns
    -------
    activator, inhibitor : np.ndarray
        Arrays of shape (Ny, Nx).
    """
    activator = np.zeros((Ny, Nx), dtype=float)
    inhibitor = np.zeros((Ny, Nx), dtype=float)
    n_points = int(n_points)
    if n_points > 0:
        if spike_indices is None:
            spike_indices = np.random.choice(Ny * Nx, size=n_points, replace=False)
        for idx in spike_indices:
            activator[idx // Nx, idx % Nx] = set_peak_height
    return activator, inhibitor