"""JSON conversion of backend data for the browser: numpy arrays never become JSON lists, they go to the bounded
ArrayStore and the JSON holds {'$array': id, 'shape', 'dtype'} (bytes at GET /array/<id>, little-endian, C order)."""
import dataclasses
import enum
import itertools
import math
import os
import secrets
import threading
from collections import OrderedDict

import numpy as np

ARRAY_KEY = '$array'
MAX_STORED_ARRAYS = 4096
MAX_STORED_BYTES = 512 * 1024 ** 2
_TUPLE_KEY_SEPARATOR = '/'   # dict keys that are tuples ((physics, feature) of LiveResults) -> 'physics/feature'


class ArrayStore:
    """Thread-safe LRU of arrays served at /array/<id>; the oldest go first past MAX_STORED_ARRAYS / _BYTES (a client
    fetching late gets 404 and re-reads the state). Ids carry a random prefix per store: a page still holding ids of a
    server that was restarted on the same port gets 404, never another array under a reused number."""

    def __init__(self, max_items=MAX_STORED_ARRAYS, max_bytes=MAX_STORED_BYTES):
        self._max_items = max_items
        self._max_bytes = max_bytes
        self._arrays = OrderedDict()          # id -> little-endian C-contiguous ndarray
        self._bytes = 0
        self._ids = itertools.count(1)
        self._prefix = secrets.token_hex(4) + '-'
        self._lock = threading.Lock()

    def put(self, array) -> dict:
        """Store a copy-free little-endian view (a copy when the byte order or layout differs); returns the JSON
        reference {'$array': id, 'shape': [...], 'dtype': numpy dtype name}."""
        array = np.asarray(array)
        if array.dtype.hasobject:
            raise TypeError(f'object arrays cannot be sent as binary (shape {array.shape})')
        if array.dtype == np.bool_:
            array = array.astype(np.uint8)
        stored = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder('<'))
        with self._lock:
            array_id = f'{self._prefix}{next(self._ids)}'
            self._arrays[array_id] = stored
            self._bytes += stored.nbytes
            while self._arrays and (len(self._arrays) > self._max_items or self._bytes > self._max_bytes):
                _, dropped = self._arrays.popitem(last=False)
                self._bytes -= dropped.nbytes
        return {ARRAY_KEY: array_id, 'shape': list(stored.shape), 'dtype': stored.dtype.name}

    def get(self, array_id):
        """The stored ndarray (marked most recently used), None when unknown or evicted."""
        with self._lock:
            array = self._arrays.get(array_id)
            if array is not None:
                self._arrays.move_to_end(array_id)
            return array


def to_jsonable(value, arrays):
    """JSON-safe copy of backend data: dataclasses -> dicts of their fields, tuples / sets -> lists, non-finite floats
    -> None, ndarrays -> ArrayStore references; TypeError for anything else (fail loudly: extend this function)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return to_jsonable(value.item(), arrays)
        if value.dtype.hasobject:
            return [to_jsonable(item, arrays) for item in value.tolist()]
        return arrays.put(value)
    if isinstance(value, np.generic):
        return to_jsonable(value.item(), arrays)
    if isinstance(value, complex):
        return {'re': to_jsonable(value.real, arrays), 'im': to_jsonable(value.imag, arrays)}
    if isinstance(value, dict):
        return {_key_text(key): to_jsonable(item, arrays) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(item, arrays) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_jsonable(getattr(value, field.name), arrays) for field in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return to_jsonable(value.value, arrays)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise TypeError(f'cannot send a {type(value).__module__}.{type(value).__qualname__} to the browser '
                    f'(open_sol.web.jsonify.to_jsonable)')


def field_payload(field, arrays) -> dict:
    """live_frame event of a FieldData: {id, shape, dtype} of its values (float32 image) and meta = every other field
    (cell centres / mapped centres / triangulation arrays as ArrayStore references)."""
    reference = arrays.put(field.values)
    meta = {item.name: to_jsonable(getattr(field, item.name), arrays)
            for item in dataclasses.fields(field) if item.name != 'values'}
    # the live panel's title and colour limits (app.js fetchFrame reads meta.label / unit / symmetric)
    meta.update(label=field.info.label, unit=field.info.shown_unit, symmetric=bool(field.info.signed))
    return {'id': reference[ARRAY_KEY], 'shape': reference['shape'], 'dtype': reference['dtype'], 'meta': meta}


def _key_text(key) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, tuple):
        return _TUPLE_KEY_SEPARATOR.join(str(part) for part in key)
    return str(key)
