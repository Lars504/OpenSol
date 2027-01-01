"""Typed view of the model canvas (the Figure box: axis limits and tick steps, colour bar tick step): the texts of its
fields in the units shown -> the PlotStyle fields axis_view / colorbar_step in SI units, refused with a message that
names the field. PlotStyle.axis_view: {axis name: [lowest, highest, tick step] in m, None = automatic}."""
import math

from .plot_style_form import MAX_FIXED_TICKS

_PARTS = ('lowest value', 'highest value', 'tick step')


def check_axis_view(value):
    """ValueError unless value is a PlotStyle.axis_view: three numbers or None per axis, rising limits, a step > 0."""
    for axis, entry in value.items():
        if not isinstance(entry, (list, tuple)) or len(entry) != 3 or not all(
                part is None or isinstance(part, (int, float)) and not isinstance(part, bool) and math.isfinite(part)
                for part in entry):
            raise ValueError(f'axis {axis!r}: expected [lowest, highest, tick step] in m (null = automatic), got '
                             f'{entry!r}')
        low, high, step = entry
        if low is not None and high is not None and not low < high:
            raise ValueError(f'axis {axis!r}: the lowest value {low:g} m must be below the highest {high:g} m')
        if step is not None and not step > 0.0:
            raise ValueError(f'axis {axis!r}: the tick step must be above 0, got {step:g} m')


def axis_view_entry(axis, texts, scale, unit, extent):
    """[lowest, highest, tick step] in m (None where the text is empty) of an axis' three fields typed in the shown
    unit (scale: metres in it); extent: (low, high) [m] the whole model is drawn over along the axis, which gives a side
    left empty."""
    low, high, step = (_number(text, f'{axis}: {part}') for text, part in zip(texts, _PARTS, strict=True))
    first, last = (value / scale for value in extent)
    bottom, top = first if low is None else low, last if high is None else high
    model = f'the model reaches from {first:.6g} to {last:.6g} {unit}'
    if not bottom < top:
        raise ValueError(f'{axis}: the lowest value {bottom:.6g} must be below the highest {top:.6g} {unit}'
                         + (f' ({model})' if low is None or high is None else ''))
    if bottom >= last or top <= first:
        raise ValueError(f'{axis}: nothing to show from {bottom:.6g} to {top:.6g} {unit}: {model}')
    _check_step(axis, step, bottom, top, unit)
    return [None if value is None else value * scale for value in (low, high, step)]


def colorbar_step(text, low, high, log, unit):
    """Tick step of the colour bar (0.0 = automatic) typed in the field's unit, over the shown levels low .. high."""
    step = _number(text, 'colour bar: tick step')
    if step is None:
        return 0.0
    if log:
        raise ValueError('colour bar: a logarithmic scale has its ticks at the powers of ten, no tick step')
    _check_step('colour bar', step, low, high, unit)
    return step


def _number(text, what):
    text = str(text or '').strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ValueError(f'{what}: {text!r} is not a number (write 2.5 or 1e-3)')
    return value


def _check_step(what, step, low, high, unit):
    if step is None:
        return
    if not step > 0.0:
        raise ValueError(f'{what}: the tick step must be above 0, got {step:g}')
    count = (high - low) / step
    if count > MAX_FIXED_TICKS:
        raise ValueError(f'{what}: a tick step of {step:g} {unit} gives {count:.3g} ticks from {low:.6g} to '
                         f'{high:.6g} {unit} (at most {MAX_FIXED_TICKS})')
