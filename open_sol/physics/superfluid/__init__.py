"""Superfluid helium-4 films (third sound) on solid surfaces: film laws (laws), the finite element film spaces on planes,
curves and 3D surfaces (space, space_curve, space_surface), the static thickness (static_profile), the linear wave system
with its driven response (linear) and its modes (modes). The definition modules are imported by the registry only."""
from .laws import VanDerWaals
from .linear import DrivenFilm, FilmResponse, LinearFilm, film_about
from .modes import FilmMode, FilmModes, solve_film_modes
from .space import FilmSpace, exposed_facets, planar_film_space
from .space_curve import line_film_space, outline_film_space
from .space_surface import surface_film_space
from .static_profile import StaticProfile, solve_static_profile

__all__ = ('VanDerWaals', 'DrivenFilm', 'FilmResponse', 'LinearFilm', 'film_about', 'FilmMode', 'FilmModes',
           'solve_film_modes', 'FilmSpace', 'exposed_facets', 'planar_film_space', 'line_film_space', 'outline_film_space',
           'surface_film_space', 'StaticProfile', 'solve_static_profile')
