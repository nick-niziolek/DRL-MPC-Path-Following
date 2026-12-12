import numpy as np

def get_path_segments(path):
    """
    Generate segments of the path defined by a sequence of waypoints.

    Parameters:
    path (list of tuples): A list of waypoints, where each waypoint is represented as a tuple (x, y).

    Returns:
    list of tuples: A list of segments, where each segment is represented as a tuple of two waypoints.
    """
    segments = []
    for i in range(1, len(path)):
        segments.append((path[i - 1], path[i]))
    return segments

def distance_along_segment(point, segment):
    """
    Calculate the distance from a point to a line segment defined by two waypoints.

    Parameters:
    point (tuple): The point represented as a tuple (x, y).
    segment (tuple): The segment represented as a tuple of two waypoints ((x1, y1), (x2, y2)).

    Returns:
    float: The distance from the point to the segment.
    """
    p = np.array(point)
    a = np.array(segment[0])
    b = np.array(segment[1])
    
    # Vector from a to b
    ab = b - a
    # Vector from a to p
    ap = p - a
    
    # Project point onto the line defined by the segment
    t = np.dot(ap, ab) / np.dot(ab, ab)
    
    # Clamp t to the range [0, 1] to stay within the segment
    t = max(0, min(1, t))
    
    # Find the closest point on the segment
    closest_point = a + t * ab
    
    # Return the distance from the point to the closest point on the segment
    return np.linalg.norm(p - closest_point)

def next_segment(end_point, curr_segment, path):
    """
    Determine if the end point crosses into the next segment, and if not, return the current segment.

    Parameters:
    end_point (tuple): The end point of the current segment represented as a tuple (x, y).
    curr_segment (tuple): The current segment represented as a tuple of two waypoints ((x1, y1), (x2, y2)).
    path (list of tuples): A list of waypoints, where each waypoint is represented as a tuple (x, y).

    Returns:
    tuple: The next segment if the end point crosses into it, otherwise the current segment.
    """
    segments = get_path_segments(path)
    curr_index = segments.index(curr_segment)
    if curr_index + 1 < len(segments):
        next_seg = segments[curr_index + 1]
        if distance_along_segment(end_point, next_seg) < distance_along_segment(end_point, curr_segment):
            return next_seg
    return curr_segment

def trajectory_segments(curr_segment, trajectory, path):
    """
    Determine the path segments corresponding to the trajectory points, starting from the current segment.

    Parameters:
    curr_segment (tuple): The current segment represented as a tuple of two waypoints ((x1, y1), (x2, y2)).
    trajectory (list of tuples): A list of points representing the trajectory, where each point is represented as a tuple (x, y).
    path (list of tuples): A list of waypoints, where each waypoint is represented as a tuple (x, y).

    Returns:
    list of tuples: A list of path segments corresponding to the trajectory points, starting from the current segment.
    """
    traj_segments = []
    curr_seg = curr_segment
    for i in range(1, len(trajectory)):
        traj_segment = (trajectory[i - 1], trajectory[i])
        curr_seg = next_segment(traj_segment[1], curr_seg, path)
        traj_segments.append(curr_seg)
    return traj_segments

def trajectory_distance_to_path(curr_segment, trajectory, path):
    """
    Calculate the distance of each trajectory point to the corresponding path segment.

    Parameters:
    curr_segment (tuple): The current segment represented as a tuple of two waypoints ((x1, y1), (x2, y2)).
    trajectory (list of tuples): A list of points representing the trajectory, where each point is represented as a tuple (x, y).
    path (list of tuples): A list of waypoints, where each waypoint is represented as a tuple (x, y).

    Returns:
    list of float: A list of distances from each trajectory point to the corresponding path segment.
    """
    traj_segments = trajectory_segments(curr_segment, trajectory, path)
    distances = []
    for i in range(1, len(trajectory)):
        traj_point = trajectory[i]
        traj_segment = traj_segments[i - 1]
        distances.append(distance_along_segment(traj_point, traj_segment))
    return distances