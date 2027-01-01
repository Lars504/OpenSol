"""ChannelRerun: the input channels of em_fdfd_nonlinear at the wavelengths of the next value of a reused sweep build
(SweepSpec.reuse_build): every generated channel follows its combination, the mixing table is built again."""
from dataclasses import replace

from ...model.schema import resolve_values
from .coupled_carriers import CoupledCarrierModel
from .mixing import resolve_channels


class ChannelRerun:
    """The channel specs of a NonlinearHarmonicPhysics whose wavelengths a reused build re-sets: set_wavelength(name,
    value) per input, then apply() once (NonlinearHarmonicPhysics.reset_records), so that two inputs never meet at one
    frequency in between. from_first_input: names of the media that take the first input channel as the wavelength
    their values hold at (a build of another value would convert them there)."""

    def __init__(self, solver, specs, from_first_input=()):
        self._solver = solver
        self._specs = {spec.name: spec for spec in specs}
        self._changed = False
        self.from_first_input = tuple(from_first_input)

    def set_wavelength(self, name, wavelength):
        """Vacuum wavelength [m] of an input channel for the next run."""
        self._specs[name] = replace(self._specs[name], wavelength=float(wavelength))
        self._changed = True

    def refusal(self) -> str:
        """Why a retuned build differs from a new one, '' when it does not."""
        if self.from_first_input:
            return (f"the nonlinear media {', '.join(self.from_first_input)} take the swept first input wavelength as "
                    'the one their values hold at (set their reference_wavelength)')
        if any(isinstance(medium.carriers, CoupledCarrierModel) for medium in self._solver.media):
            return 'a coupling gives it free carriers at the index of the first wavelength'
        return ''

    def apply(self):
        """Move the channels: new frequencies, cleared records and port modes of every channel, a new mixing table
        (Miller factors, Raman gains) at the next solve. ValueError when the combinations give no such channels."""
        if not self._changed:
            return
        self._changed = False
        solver = self._solver
        channels, _ = resolve_channels(tuple(self._specs.values()))
        solver.channels = channels
        solver.store.channels = tuple(channels)
        first = solver.input_names[0]
        solver.reference_omega = next(channel.omega for channel in channels if channel.frequency_name == first)
        for channel, physics in zip(channels, solver.channel_physics):
            physics.setting_omega = channel.omega
            physics.reset_records()
            told = len(physics.runtime_warnings)
            physics._solve_port_modes()
            solver.runtime_warnings.extend(f'channel {channel.name}: {text}' for text in physics.runtime_warnings[told:])
        solver.mixing = None


def _holds_at_first_input(values, order) -> bool:
    """Whether a chi(order) medium converts one of its values at the wavelength of the first input channel."""
    if values['reference_wavelength'] is not None:
        return False
    return values['miller_scaling'] or (order == 3 and (
        values['strength'] == 'n2_beta' or values['raman'] != 'off' or values['free_carriers']))


def follow_channel_wavelengths(ctx, solver, physics_spec, specs, channel_type, medium_types):
    """Register the channels' `wavelength` params with a reused sweep build. specs: the ChannelSpecs of the solver,
    medium_types: {feature type name: order} of the bulk media."""
    features = [feature for feature in physics_spec.features if feature.enabled]
    type_of = ctx.registry.physics_type(physics_spec.type).feature_type

    def values_of(feature):
        return resolve_values(type_of(feature.type).params, feature.params, ctx.parameters)
    media = [feature.name for feature in features if feature.type in medium_types
             and _holds_at_first_input(values_of(feature), medium_types[feature.type])]
    rerun = ChannelRerun(solver, specs, media)
    inputs = {spec.name for spec in specs if spec.wavelength is not None}
    followed = [ctx.follow_parameters(feature.params, values_of(feature), ('wavelength',),
                                      lambda wavelength, name=feature.name: rerun.set_wavelength(name, wavelength),
                                      solver, f"channel '{feature.name}' wavelength")
                for feature in features if feature.type == channel_type and feature.name in inputs]
    if any(followed):
        solver.channel_rerun = rerun
        solver.rerun_refuses_loops = True   # sweep_reuse.refused_reruns: the permittivity a loop left
