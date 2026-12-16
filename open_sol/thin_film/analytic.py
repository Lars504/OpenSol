"""Closed-form thin-film references (host numpy): Fresnel coefficients of one interface at any angle (complex angles
beyond the critical angle), the Brewster and critical angles, the Airy coefficients of a single film, the peak
reflectance of a quarter-wave Bragg mirror and the incoherent multiple-reflection sum of a thick slab; written
independently of tmm so the self-tests can compare the two.

Conventions as tmm (exp(+j omega t), N = n - j k, r_p the H_y ratio, t the E amplitude ratio); `beta` = n_a sin(angle)
is the conserved tangential index, angles in radians, lengths and vacuum wavelengths in metres."""
import math

import numpy as np


def normal_index(index, beta):
    """N cos(theta) = sqrt(N^2 - beta^2) of a medium of index N (n - j k) for tangential index beta, on the branch
    Im <= 0 (a wave decaying along +z, also beyond the critical angle) with Re >= 0 when real."""
    value = np.sqrt(np.asarray(index, dtype=np.complex128) ** 2 - np.asarray(beta, dtype=np.complex128) ** 2)
    return np.where((value.imag > 0.0) | ((value.imag == 0.0) & (value.real < 0.0)), -value, value)


def interface(index_a, index_b, beta):
    """{'r_s', 'r_p', 't_s', 't_p'} of the interface a -> b for tangential index beta: r_s = (c_a - c_b) / (c_a + c_b),
    r_p = (N_b^2 c_a - N_a^2 c_b) / (N_b^2 c_a + N_a^2 c_b), t_s = 2 c_a / (c_a + c_b), t_p = 2 N_a N_b c_a / (N_b^2 c_a
    + N_a^2 c_b), with c = N cos(theta) (normal_index)."""
    index_a = np.asarray(index_a, dtype=np.complex128)
    index_b = np.asarray(index_b, dtype=np.complex128)
    c_a, c_b = normal_index(index_a, beta), normal_index(index_b, beta)
    p_denominator = index_b ** 2 * c_a + index_a ** 2 * c_b
    return {'r_s': (c_a - c_b) / (c_a + c_b), 'r_p': (index_b ** 2 * c_a - index_a ** 2 * c_b) / p_denominator,
            't_s': 2.0 * c_a / (c_a + c_b), 't_p': 2.0 * index_a * index_b * c_a / p_denominator}


def fresnel(ambient_index, index, angle):
    """Fresnel coefficients (interface) of a wave from a lossless ambient of real index at `angle` [rad] into a medium
    of index N (complex allowed: lossy, or evanescent beyond the critical angle)."""
    return interface(ambient_index, index, float(ambient_index) * np.sin(angle))


def brewster_angle(ambient_index, index):
    """Brewster angle [rad] arctan(n / n_a) between lossless media (r_p = 0)."""
    return math.atan2(float(index), float(ambient_index))


def critical_angle(ambient_index, index):
    """Critical angle [rad] arcsin(n / n_a) of total internal reflection (needs n < n_a)."""
    if not 0.0 < float(index) < float(ambient_index):
        raise ValueError(f'critical_angle needs 0 < index < ambient_index, got {index!r}, {ambient_index!r}')
    return math.asin(float(index) / float(ambient_index))


def single_film(ambient_index, film_index, substrate_index, thickness, wavelength, angle):
    """Airy coefficients {'r_s', 'r_p', 't_s', 't_p'} of one film of thickness [m] between a lossless ambient and a
    substrate: r = (r01 + r12 e^{-2 j delta}) / (1 + r01 r12 e^{-2 j delta}), t = t01 t12 e^{-j delta} / (same
    denominator), delta = 2 pi c_1 d / wavelength; reference planes at the film's two faces."""
    beta = float(ambient_index) * np.sin(angle)
    first = interface(ambient_index, film_index, beta)
    second = interface(film_index, substrate_index, beta)
    delta = 2.0 * math.pi * normal_index(film_index, beta) * float(thickness) / float(wavelength)
    single, double = np.exp(-1j * delta), np.exp(-2j * delta)
    coefficients = {}
    for polarisation in ('s', 'p'):
        r01, r12 = first[f'r_{polarisation}'], second[f'r_{polarisation}']
        denominator = 1.0 + r01 * r12 * double
        coefficients[f'r_{polarisation}'] = (r01 + r12 * double) / denominator
        through = first[f't_{polarisation}'] * second[f't_{polarisation}']
        coefficients[f't_{polarisation}'] = through * single / denominator
    return coefficients


def transmittance(ambient_index, substrate_index, angle, t_s, t_p):
    """(T_s, T_p) of E transmission amplitudes into a substrate from a lossless ambient: T_s = Re(c_s) |t_s|^2 / c_a,
    T_p = Re(c_s / N_s^2) |N_s t_p|^2 / c_a (c = N cos theta; the p flux follows H = N E)."""
    beta = float(ambient_index) * np.sin(angle)
    c_a = float(ambient_index) * np.cos(angle)
    index = np.asarray(substrate_index, dtype=np.complex128)
    c_s = normal_index(index, beta)
    return (c_s.real * np.abs(t_s) ** 2 / c_a,
            (c_s / index ** 2).real * np.abs(index * t_p) ** 2 / c_a)


def bragg_peak_reflectance(ambient_index, substrate_index, high_index, low_index, pairs):
    """Normal-incidence reflectance at the design wavelength of (H L)^pairs quarter-wave layers (H facing the ambient)
    on a substrate, lossless: ((n_a n_L^{2N} - n_s n_H^{2N}) / (n_a n_L^{2N} + n_s n_H^{2N}))^2."""
    low_power = float(low_index) ** (2 * int(pairs))
    high_power = float(high_index) ** (2 * int(pairs))
    value = ((float(ambient_index) * low_power - float(substrate_index) * high_power)
             / (float(ambient_index) * low_power + float(substrate_index) * high_power))
    return value * value


def incoherent_slab(ambient_index, slab_index, thickness, wavelength):
    """(R, T) at normal incidence of a thick incoherent slab of index n - j k (k << n) with the same lossless medium on
    both sides: R = R1 + (1 - R1)^2 R1 a^2 / (1 - R1^2 a^2), T = (1 - R1)^2 a / (1 - R1^2 a^2), R1 = |(n_a - N) /
    (n_a + N)|^2, a = exp(-4 pi k d / wavelength) (the interface terms of order k / n are neglected)."""
    index = complex(slab_index)
    first = abs((float(ambient_index) - index) / (float(ambient_index) + index)) ** 2
    attenuation = math.exp(4.0 * math.pi * index.imag * float(thickness) / float(wavelength))
    denominator = 1.0 - first ** 2 * attenuation ** 2
    return (first + (1.0 - first) ** 2 * first * attenuation ** 2 / denominator,
            (1.0 - first) ** 2 * attenuation / denominator)
