"""Choose a reachable work pose from server-side visibility checks."""
from .pathfinder import AStarPathfinder, LocalVoxelMap
from .skills import NavigateSkill
from .types import Vec3


def choose_work_pose(snapshot, positions, excluded=()):
    grid = LocalVoxelMap.from_runtime(snapshot.info, snapshot.agent_index)
    if grid is None:
        return None
    planner = AStarPathfinder(grid.is_solid, max_visited=1500, max_drop=1)
    start = NavigateSkill._standable_start(planner, NavigateSkill._block(snapshot.position))
    if start is None:
        return None
    candidates = sorted((Vec3.from_value(p) for p in (positions or ())),
                        key=lambda p: p.distance(snapshot.position))
    for pose in candidates[:16]:
        if (pose.x, pose.y, pose.z) in excluded or (pose.horizontal_distance(snapshot.position) < .2
                and abs(pose.y-snapshot.position.y) < .75):
            continue
        if planner.plan(start, NavigateSkill._block(pose), radius=.25).found:
            return pose
    return None
