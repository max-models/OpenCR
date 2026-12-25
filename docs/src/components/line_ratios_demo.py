"""The second live demo of the docs: Balmer line ratios of atomic hydrogen.

It runs in the browser (Pyodide). The model is ``hydrogen/atomic/basic`` with the
ground state and the proton prescribed, optically thin. The rate coefficients
depend on the electron temperature only and the quasi-static reduction
(`opencr.kinetics.effective.quasi_static`) on the temperature and the electron
density, so both are kept; the neutral density only combines the two parts of a
population. ``run`` takes the values of the controls and returns the two figures
and the numbers.
"""

import functools

import numpy as np

import opencr
from opencr.kinetics.effective import quasi_static

N_MAX = 30
#: The choices of the control: the reactions of the two lines (upper-lower).
RATIOS = {
    "H-β / H-α": ("A:4-2", "A:3-2"),
    "H-γ / H-α": ("A:5-2", "A:3-2"),
    "H-γ / H-β": ("A:5-2", "A:4-2"),
}
#: The electron temperatures (eV) and densities (m^-3) of the two curves.
TEMPERATURES = np.geomspace(0.5, 30.0, 21)
DENSITIES = np.geomspace(1.0e16, 1.0e21, 21)


@functools.cache
def _model():
    return opencr.load_model("hydrogen/atomic/basic", n_max=N_MAX)


def _conditions(temperature, electron_density):
    # the densities of the drivers do not enter the coefficients
    return opencr.Conditions(
        electron_temperature=temperature,
        electron_density=electron_density,
        densities={"H(n=1)": electron_density, "H+": electron_density},
    )


@functools.lru_cache(maxsize=256)
def _rates(temperature):
    model = _model()
    rates = model.rate_coefficients(_conditions(temperature, 1.0e19))
    return np.array([rates[name] for name in model.evaluator.names])


@functools.lru_cache(maxsize=1024)
def _lines(temperature, electron_density):
    """A_ul of every Balmer line used and n_u per n(H(n=1)) and per n(H+)."""
    model = _model()
    rates = _rates(temperature)
    reduction = quasi_static(
        model.network, rates, _conditions(temperature, electron_density)
    )
    order = [reduction.drivers.index(name) for name in ("H(n=1)", "H+")]
    lines = {}
    for line in {name for pair in RATIOS.values() for name in pair}:
        upper = f"H(n={line[2:].split('-')[0]})"
        row = reduction.coefficients[reduction.excited.index(upper)][order]
        lines[line] = (rates[model.evaluator.names.index(line)], row)
    return lines


def _ratio(ratio, temperature, electron_density, neutral_fraction):
    lines = _lines(float(temperature), float(electron_density))
    drivers = np.array([neutral_fraction, 1.0])
    top, bottom = (
        lines[name][0] * (lines[name][1] @ drivers) for name in RATIOS[ratio]
    )
    return float(top / bottom)


def _figure(x, y, marker_x, marker_y, x_title, ratio):
    return {
        "data": [
            {"x": x.tolist(), "y": y, "mode": "lines"},
            {
                "x": [marker_x],
                "y": [marker_y],
                "mode": "markers",
                "marker": {"size": 10},
            },
        ],
        "layout": {
            "xaxis": {
                "title": {"text": x_title},
                "type": "log",
                "exponentformat": "power",
            },
            "yaxis": {"title": {"text": f"{ratio} (photons)"}, "rangemode": "tozero"},
            "showlegend": False,
        },
    }


def run(
    ratio="H-β / H-α",
    electron_temperature=3.0,
    electron_density=1.0e19,
    neutral_fraction=1.0,
):
    """Return a Balmer line ratio against T_e and against n_e.

    Args:
        ratio: A key of `RATIOS`.
        electron_temperature: Electron temperature in eV.
        electron_density: Electron density in m^-3, also the proton density.
        neutral_fraction: n(H(n=1)) / n_e.

    Returns:
        The Plotly figures of the ratio of the photon emissivities against the
        electron temperature and against the electron density (``figure``), and
        the ratio with the share of each line that comes from the ground state
        (``numbers``).
    """
    temperature = float(electron_temperature)
    ne = float(electron_density)
    x = float(neutral_fraction)
    value = _ratio(ratio, temperature, ne, x)
    figures = [
        _figure(
            TEMPERATURES,
            [_ratio(ratio, t, ne, x) for t in TEMPERATURES],
            temperature,
            value,
            "electron temperature (eV)",
            ratio,
        ),
        _figure(
            DENSITIES,
            [_ratio(ratio, temperature, n, x) for n in DENSITIES],
            ne,
            value,
            "electron density (m⁻³)",
            ratio,
        ),
    ]
    numbers = {ratio: value}
    lines = _lines(temperature, ne)
    for name, label in zip(RATIOS[ratio], ratio.split(" / "), strict=True):
        ground, ion = lines[name][1] * (x, 1.0)
        numbers[f"{label} from the ground state"] = float(ground / (ground + ion))
    return {"figure": figures, "numbers": numbers}
