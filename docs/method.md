# Method

## The points of a spectrum

A power density measured with $M$ independent spectra is not at the right value $S$. It follows a gamma law with mean $S$ and a relative scatter $1/\sqrt{M}$. Its logarithm is below $\ln S$ on average, by $\ln M - \psi(M)$, where $\psi$ is the digamma function: 0.58 for one spectrum, 0.18 for three. This is why a straight line on a log-log plot is too low.

`fit` finds the curve with the largest likelihood [1]. This is the one with the smallest

$$D = 2wM\sum_i\left(\frac{P_i}{S_i} - 1 - \ln\frac{P_i}{S_i}\right)$$

where $P_i$ are the points and $S_i$ the curve. The points of a spectrum share information with their neighbours because of the window. The factor $w$ corrects it. For a window $v_n$ of $N$ points,

$$w = \frac{\left(\sum v_n^2\right)^2}{N\sum v_n^4}$$

It is 0.51 for the window of Hann and 0.24 for the flat top. The errors come from the information of Fisher with the same factor.

`Spectrum.from_signal` uses the method of Welch [2], with half of the points shared between segments, and counts how many of them are independent. When `averages` is not known it is found from the scatter of the points: the variance of $\ln P$ is $\psi_1(M)$, the trigamma function.

The points near zero frequency have the constant part of the signal, widened by the window. They are not used. `Spectrum.lowest` says where they end.

## Is the model right?

With the right model, the mean and the deviation of $D$ are known. The misfit is the distance to that mean, in deviations. In 150 simulated measurements it is -0.1 ± 1.0.

The number of parts is the one with the lowest Bayesian information criterion, $D + k\ln(wn)$, with $k$ unknowns and $n$ points.

## The kinds of noise

| | Power density | From |
|---|---|---|
| `Flicker` | $A/f^\gamma$ | many traps, or the mobility |
| `White` | constant | heat, the discrete charge, the amplifier |
| `Lorentzian` | $S_0/\left(1 + (f/f_c)^2\right)$ | one kind of trap |

A trap that waits a mean time $\tau_c$ to take an electron and $\tau_e$ to give it back, and that changes the current by $\Delta I$, has [3]

$$S(f) = \frac{4\Delta I^2}{(\tau_c + \tau_e)\left[\left(1/\tau_c + 1/\tau_e\right)^2 + (2\pi f)^2\right]}$$

## From the noise to the traps

An electron goes to a trap of the oxide by the tunnel effect, and the time grows as $e^{x/\lambda}$ with the depth $x$. With traps at all the depths the sum of their spectra is $1/f$ [4]. The voltage of the gate then has the noise

$$S_{V_{fb}} = \frac{q^2 kT N_t \lambda}{W L C_{ox}^2 f}$$

where $N_t$ is the density of traps for each volume and energy. `Traps.density` uses $1/\lambda = 10^8$ 1/cm, the usual value for silicon and its oxide. The noise of the current is

$$S_I = \left(g_m + \Omega I\right)^2 S_{V_{fb}}$$

The term with $\Omega = \alpha\mu C_{ox}$ is there if a full trap also slows the other electrons down [5]. If the noise comes from the mobility [6], in the linear region

$$\frac{S_I}{I^2} = \frac{\alpha_H}{N f} = \frac{\alpha_H q\mu V_D}{L^2 I f}$$

with $N$ carriers in the channel. `explain` fits the three models and takes the one with the lowest criterion.

## Any device

In a short transistor, or with a high drain voltage, the channel is not uniform, and an electron in a trap stops more current in some places than in others. `opentcad` finds this change $\delta I(x)$ for all the places with one more linear solve. For a device of width $W$

```math
S_I = \frac{kT N_t\lambda W}{f}\int \delta I(x)^2\,dx
```

In a long and uniform channel $\delta I = q g_m/(WLC_{ox})$ at all the places, and this is the formula above. If a full trap also slows the other electrons down, $\delta I$ has a second part that is proportional to $\alpha$, and $S_I$ is a parabola in $\alpha$. `explain_device` calculates it at three values, so the fit does not solve the device again. `scattering` is this $\alpha$, in V s/C. The noise of the mobility is the sum of $\alpha_H/N$ in each small piece of the device.

## Limits

- The formulas of `Transistor` are for a uniform channel: a long transistor with a low drain voltage. For others use `explain_device`.
- `explain_device` needs the shape and the doping of the device. If the simulated current is far from the measured one, the density is not right either.
- A small transistor has few traps, and another one with the same oxide has a different noise. The errors do not include it.
- The noise at 1 Hz is used for the density. If the exponent is far from 1 the traps are not uniform in depth, and the density is only the one at the depth that corresponds to 1 Hz.
- The noise of the contacts is not separated from the one of the channel. Compare transistors of several lengths to find it.
- `fit` needs a spectrum that does not change during the measurement. A drift looks like a noise with an exponent near 2.

## References

1. E. R. Anderson, T. L. Duvall, S. M. Jefferies, Astrophys. J. 364, 699 (1990).
2. P. D. Welch, IEEE Trans. Audio Electroacoust. 15, 70 (1967).
3. S. Machlup, J. Appl. Phys. 25, 341 (1954).
4. A. L. McWhorter, in *Semiconductor Surface Physics*, University of Pennsylvania Press (1957).
5. G. Ghibaudo, O. Roux, C. Nguyen-Duc, F. Balestra, J. Brini, Phys. Status Solidi A 124, 571 (1991).
6. F. N. Hooge, Phys. Lett. A 29, 139 (1969).
