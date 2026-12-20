"""How big a place is, in km across: the first component of every radius.

Whenever a candidate carries a real OSM / Overture polygon bounding box (Italy OSM/Overture
or global Overture extents), the uncertainty radius is derived directly from the polygon's
bounding box (`polygon_radius_km`): the semi-major span `max(w, h) / 2` for compact
settlements (`fclass == 'P'`) and the half-diagonal `diag / 2` for linear, irregular, or
regional features — avoiding off-center corner blowup when a town sits on a coast or edge.

Otherwise, first- or second-level units and countries are measured from their own GeoNames
settlements (5th to 95th percentile), and every other place takes the typical size of its
feature code (`TYPICAL_KM`, class default after it). Sizes are diameters; the radius
component is half of one.
"""

from __future__ import annotations

import math
from functools import lru_cache

from georef.candidates import index
from georef.candidates.retrieve import COUNTRY_CODES, Candidate

#: Typical diameter by feature code, km. Rough on purpose: the radius is honest when it
#: is of the right order, and a measured size replaces it wherever one exists.
TYPICAL_KM = {
    # settlements
    "PPL": 2, "PPLL": 1, "PPLF": 1, "PPLQ": 1, "PPLW": 1, "PPLH": 1, "PPLX": 2,
    "PPLA4": 3, "PPLA3": 3, "PPLA2": 6, "PPLA": 10, "PPLC": 20, "PPLG": 10, "PPLS": 3,
    "PPLR": 1, "STLMT": 1,
    # administrative units below the second level
    "ADM3": 12, "ADM4": 6, "ADM5": 3, "ADMD": 10, "ADM3H": 12, "ADM4H": 6, "PRSH": 10,
    # relief
    "MT": 3, "PK": 1, "PKS": 4, "HLL": 2, "HLLS": 6, "MTS": 40, "RDGE": 6, "PASS": 1,
    "SPUR": 2, "SLP": 2, "CLF": 1, "CRQ": 1, "PLAT": 15, "PLN": 20, "UPLD": 20, "VAL": 10,
    "VALS": 20, "GRGE": 3, "RVN": 2, "CNYN": 5, "DPR": 3, "CAVE": 0.5, "ISL": 10, "ISLS": 30,
    "PEN": 15, "CAPE": 2, "BCH": 2, "DUNE": 2, "DLTA": 15, "RK": 0.5, "RKS": 1, "MND": 0.5,
    "GLCR": 5, "VLC": 8, "CRTR": 2,
    # water
    "STM": 30, "STMI": 10, "STMS": 20, "STMX": 10, "CNL": 10, "LK": 3, "LKS": 6, "LGN": 4,
    "RSV": 4, "SPNG": 0.5, "SPNS": 1, "WLL": 0.5, "WTRH": 0.5, "BAY": 10, "COVE": 1,
    "GULF": 80, "SEA": 300, "STRT": 20, "FLLS": 0.5, "MRSH": 3, "SWMP": 3, "LKI": 3,
    # areas
    "AREA": 10, "RGN": 80, "RGNH": 80, "LCTY": 2, "FRST": 5, "PRK": 10, "RESN": 10,
    "RESF": 5, "OAS": 2, "DSRT": 300, "CST": 30, "GRAZ": 2, "FLD": 1, "VIN": 1,
}
CLASS_KM = {"P": 2, "A": 20, "T": 3, "H": 5, "L": 10, "V": 3, "S": 0.5, "R": 5, "U": 20}
UNIT_CODES = ("ADM1", "ADM2", "ADM1H", "ADM2H")


def km_between(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a_lat, a_lon, b_lat, b_lon))
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(min(1.0, h)))


def gap_km(a: Candidate, b: Candidate) -> float:
    """Shortest distance in km between `a` and `b`, using real polygon bounding boxes when
    available (0 km when one lies inside or overlaps the other's box)."""
    ay0, ax0, ay1, ax1 = a.bbox if a.bbox is not None else (a.lat, a.lon, a.lat, a.lon)
    by0, bx0, by1, bx1 = b.bbox if b.bbox is not None else (b.lat, b.lon, b.lat, b.lon)
    if ay1 < by0:
        la1, la2 = ay1, by0
    elif by1 < ay0:
        la1, la2 = ay0, by1
    else:
        la1 = la2 = max(ay0, by0)
    if ax1 < bx0:
        lo1, lo2 = ax1, bx0
    elif bx1 < ax0:
        lo1, lo2 = ax0, bx1
    else:
        lo1 = lo2 = max(ax0, bx0)
    return km_between(la1, lo1, la2, lo2)


@lru_cache(maxsize=2048)
def measured_km(cc: str, admin1: str | None = None, admin2: str | None = None) -> float | None:
    """The spread of a unit's settlements (diagonal of the 5-95% box), or None."""
    where = ["cc = ?", "fclass = 'P'"]
    args: list = [cc]
    if admin1 is not None:
        where.append("admin1 = ?")
        args.append(admin1)
    if admin2 is not None:
        where.append("admin2 = ?")
        args.append(admin2)
    row = index.shared().execute(
        "select count(*), quantile_cont(lat, 0.05), quantile_cont(lat, 0.95), "
        "quantile_cont(lon, 0.05), quantile_cont(lon, 0.95) from places where "
        + " and ".join(where), args).fetchone()
    if not row or row[0] < 5:
        return None
    _, la0, la1, lo0, lo1 = row
    return max(1.0, km_between(la0, lo0, la1, lo1))


def has_polygon(c: Candidate) -> bool:
    """True when `c` carries a real OSM / Overture polygon/way extent."""
    return c.bbox is not None or c.extent_km is not None


def polygon_radius_km(c: Candidate) -> float | None:
    """Radius from `c`'s polygon bounding box: `max(width, height) / 2` for compact
    settlements (`fclass == 'P'`) and `diagonal / 2` for linear/irregular/regional features."""
    if c.bbox is not None:
        y0, x0, y1, x1 = c.bbox
        if c.fclass == "P":
            mid_y = (y0 + y1) / 2.0
            mid_x = (x0 + x1) / 2.0
            w = km_between(mid_y, x0, mid_y, x1)
            h = km_between(y0, mid_x, y1, mid_x)
            return max(w, h) / 2.0
        return km_between(y0, x0, y1, x1) / 2.0
    if c.extent_km is not None:
        return c.extent_km / 2.0
    return None


def typical_size_km(c: Candidate) -> float:
    """Feature-code typical diameter (km), ignoring enclosing administrative/polygon extents."""
    if c.fcode in TYPICAL_KM:
        return float(TYPICAL_KM[c.fcode])
    return float(CLASS_KM.get(c.fclass or "", 5))


def size_km(c: Candidate) -> float:
    """Diameter of the place, km (real polygon extent where available; GeoNames elsewhere)."""
    poly_r = polygon_radius_km(c)
    if poly_r is not None:
        return max(0.5, 2.0 * poly_r)
    if c.cc and c.fcode in COUNTRY_CODES:
        return measured_km(c.cc) or 500.0
    if c.cc and c.fcode in ("ADM1", "ADM1H") and c.admin1:
        return measured_km(c.cc, c.admin1) or 150.0
    if c.cc and c.fcode in ("ADM2", "ADM2H") and c.admin1 and c.admin2:
        return measured_km(c.cc, c.admin1, c.admin2) or 60.0
    return typical_size_km(c)


def is_unit(c: Candidate) -> bool:
    """A country or first/second-level unit: it contains places rather than being one."""
    return c.fcode in COUNTRY_CODES or c.fcode in UNIT_CODES


def contains(unit: Candidate, c: Candidate) -> bool | None:
    """Whether a unit holds a place, by admin codes; None when the codes cannot say."""
    if not unit.cc or not c.cc:
        return None
    if unit.fcode in COUNTRY_CODES:
        return c.cc == unit.cc
    if c.cc != unit.cc:
        return False
    # A broader enclosing unit (e.g. PCLI beside ADM1, or ADM1 beside ADM2) is never
    # contradicted by a narrower unit inside the same country/region.
    if c.fcode in COUNTRY_CODES:
        return None
    c_a1 = None if c.admin1 in (None, "", "00") else c.admin1
    u_a1 = None if unit.admin1 in (None, "", "00") else unit.admin1
    if unit.fcode in ("ADM1", "ADM1H"):
        return None if (c_a1 is None or u_a1 is None) else c_a1 == u_a1
    if unit.fcode in ("ADM2", "ADM2H"):
        if c.fcode in ("ADM1", "ADM1H"):
            return None if (c_a1 is None or u_a1 is None) else (None if c_a1 == u_a1 else False)
        if c_a1 is None or u_a1 is None or c.admin2 is None or unit.admin2 is None:
            return None
        return (c_a1, c.admin2) == (u_a1, unit.admin2)
    return None
