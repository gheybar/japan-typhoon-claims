# pipeline/utils/geo_utils.py
import numpy as np
from shapely.geometry import Point, LineString
from shapely.ops import nearest_points

from pipeline.setup import (
    WIND_SPEED_COLOR_THRESHOLDS,
    WIND_SPEED_COLOR_DEFAULT,
)

KM_PER_DEGREE_LAT = 111.32

def get_wind_speed_color(wind_speed):
    """Map wind speed (knots) to a trajectory color string."""
    for threshold, color in WIND_SPEED_COLOR_THRESHOLDS:
        if wind_speed < threshold:
            return color
    return WIND_SPEED_COLOR_DEFAULT

def km_per_degree_lon(lat):
    """
    Approximate km per degree of longitude at a given latitude.

    A degree of latitude is a fixed ~111 km as parallels are evenly spaced, but meridians
    converge toward the poles, so a degree of longitude shrinks with ``cos(latitude)`` —
    ~111 km at the equator, ~96 km at 30°N, ~91 km at 35°N (Tokyo). ``IsotachInterpolator``
    uses this to convert ``rad_mx_wnd`` (km) into a degree offset, giving the eye ellipse
    a wider lon than lat radius rather than a regular circle that would be too narrow in the
    east-west direction.

    Parameters
    ----------
    lat : float
        Latitude in degrees (i.e. a geometry's ``.y``, since GeoEngine WKT is (lon, lat)).

    Returns
    -------
    float
        Kilometres per degree of longitude at that latitude.
    """
    KM_PER_DEGREE_LON = KM_PER_DEGREE_LAT * abs(np.cos(np.radians(lat)))

    return KM_PER_DEGREE_LON

def distance_between_points_km(point1, point2):
    """
    Distance in km between two lon/lat points, scaling each axis by its own km-per-degree
    factor before combining, rather than treating the coordinate plane as though a degree of
    longitude and a degree of latitude were the same length.

    A plain ``point1.distance(point2) * KM_PER_DEGREE_LAT`` (the naive approach) over-states any
    east-west separation, since a longitude degree is shorter than a latitude degree away from
    the equator (see ``km_per_degree_lon``) — by ~22% at Tokyo's latitude for a purely east-west
    separation, zero for a purely north-south one. Decomposing into lon/lat deltas and scaling each
    independently before recombining via Pythagoras removes that bias.

    Parameters
    ----------
    point1 : shapely.geometry.Point
        The first point, in (lon, lat).
    point2 : shapely.geometry.Point
        The second point, in (lon, lat).

    Returns
    -------
    float
        Approximate distance between the two points, in km.
    """
    # Average latitude of the two points, in degrees
    average_lat = (point1.y + point2.y) / 2
    # Convert the delta from degrees longitude to km, accounting for latitude
    # The scaling factor is a small local approximation, reasonable at the sub-1000 km separations this is used for
    delta_lon_km = (point1.x - point2.x) * km_per_degree_lon(lat=average_lat)
    # Convert the delta from degrees latitude to km
    delta_lat_km = (point1.y - point2.y) * KM_PER_DEGREE_LAT
    # Use Pythagoras to combine the two deltas into a single distance in km
    distance_km = (delta_lon_km**2 + delta_lat_km**2) ** 0.5

    return distance_km

def compute_dt_closest_approach(trajectory_metadata, coords):
    """
    Calculate distance from a given point to a **Digital Typhoon** (``dt``) trajectory, plus the
    wind / pressure linearly interpolated at the on-path closest point (the same point the
    distance is measured to).

    The ``dt`` prefix is load-bearing: unlike this module's other (fully generic) helpers, this one
    is shaped by Digital Typhoon (NII) — it consumes the per-typhoon best-track GeoJSON that
    ``TrajectoryFetcher`` downloads and ``ClaimsLoader._load_single_trajectory`` parses. The wind
    and pressure it returns come straight from that file's ``properties`` (untransformed), so they
    are a *track-point interpolated* reading.

    Owns the trajectory unpacking + geometry; the caller
    (``ClaimsLoader._compute_dt_closest_approach``) handles the missing-file
    (None) case before calling this, so ``trajectory_metadata`` is always a real dict.

    Parameters
    ----------
    trajectory_metadata : dict
        Parsed Digital Typhoon trajectory from ``ClaimsLoader._load_single_trajectory`` with keys
        ``trajectory_coords`` (chronologically ordered (lon, lat) points — the order is load-bearing,
        since it defines the track ``LineString``), ``wind_dict`` and ``pressure_dict`` (each mapping
        a (lon, lat) coord -> value).
    coords : tuple
        (lat, lon) of the point (e.g. a prefecture capital). Swapped to (lon, lat)
        internally to match the trajectory's coordinate order.

    Returns
    -------
    tuple
        ``(closest_point_on_trajectory, dt_distance_to_trajectory_km, wind_at_closest_point, pressure_at_closest_point)``.
    """
    # Unpack the parsed trajectory metadata into its components
    trajectory_coords = trajectory_metadata["trajectory_coords"]
    wind_dict = trajectory_metadata["wind_dict"]
    pressure_dict = trajectory_metadata["pressure_dict"]

    trajectory_path = LineString(trajectory_coords) # Connect the chronologically ordered trajectory dots into the typhoon's path
    point = Point(coords[1], coords[0]) # Swap (lat, lon) to (lon, lat) for a given point (e.g. a prefecture capital)
    closest_point_on_trajectory = nearest_points(point, trajectory_path)[1] # Find the closest point on the path to the given point (usually in the middle between two trajectory coordinates)
    dt_distance_to_trajectory_km = distance_between_points_km(point, closest_point_on_trajectory) # Calculate the distance from the given point to its closest point on the trajectory path, in km

    # First define the space between two consecutive trajectory coordinates in the typhoon's path as a segment
    # Then calculate the distance from the start of the path to the "closest point" by walking along the individual segments
    # The end goal is to locate the segment that contains the "closest point" and then interpolate the wind/pressure values at that point
    distance_along_path = trajectory_path.project(closest_point_on_trajectory)
    # Initialise a variable to keep track of the cumulative length of the segments as we iterate through them
    cumulative_length = 0.0
    # Run a for loop for each trajectory coordinate, except the last one (since we are looking at segments between pairs of coordinates)
    for i in range(len(trajectory_coords) - 1):
        start_coord = trajectory_coords[i]
        end_coord = trajectory_coords[i + 1]
        # Calculate the length of the current segment (distance between the two consecutive trajectory coordinates)
        segment_length = Point(start_coord).distance(Point(end_coord))

        # If the cumulative length of the segments plus the current segment length is greater than or equal to the distance along the path to the "closest point",
        # or if we are at the last segment, we have found the segment that contains the closest point
        if cumulative_length + segment_length >= distance_along_path or i == len(trajectory_coords) - 2:
            # Measure the fractional position of the "closest point" along the current segment
            # 0.0 = "closest point" is at the start of the segment, 1.0 = "closest point" is at the end of the segment
            fraction = (distance_along_path - cumulative_length) / segment_length if segment_length else 0.0
            # Bound the fraction to [0.0, 1.0] to avoid any floating-point drift issues
            # E.g. if "closest point" , because of floating-point rounding, is slightly beyond the end of the final segment
            fraction = min(max(fraction, 0.0), 1.0)
            # Interpolate the wind and pressure values at the "closest point" as a weighted average of the two endpoint values, based on its fractional position along the segment
            wind_at_closest_point = wind_dict[start_coord] * (1 - fraction) + wind_dict[end_coord] * fraction
            pressure_at_closest_point = pressure_dict[start_coord] * (1 - fraction) + pressure_dict[end_coord] * fraction
            break
        # If the current segment does not contain the "closest point", add its length to the cumulative length and continue to the next segment
        cumulative_length += segment_length

    return closest_point_on_trajectory, dt_distance_to_trajectory_km, wind_at_closest_point, pressure_at_closest_point
