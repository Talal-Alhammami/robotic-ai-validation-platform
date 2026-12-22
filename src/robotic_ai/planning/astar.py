import heapq


def astar(start, goal, obstacles, width, height, step=10):

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def is_valid(x, y):

        if not (0 <= x <= width and 0 <= y <= height):
            return False

        for x1, y1, x2, y2 in obstacles:

            if x1 <= x <= x2 and y1 <= y <= y2:
                return False

        return True

    open_set = []
    heapq.heappush(open_set, (heuristic(start, goal), start))

    came_from = {}
    g_score = {start: 0}

    directions = [
        (step, 0),
        (-step, 0),
        (0, step),
        (0, -step)
    ]

    while open_set:

        _, current = heapq.heappop(open_set)

        if current == goal:

            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            return path[::-1]

        for dx, dy in directions:

            neighbor = (
                current[0] + dx,
                current[1] + dy
            )

            if not is_valid(*neighbor):
                continue

            tentative_g = g_score[current] + step

            if tentative_g < g_score.get(
                neighbor,
                float("inf")
            ):

                came_from[neighbor] = current
                g_score[neighbor] = tentative_g

                f_score = tentative_g + heuristic(
                    neighbor,
                    goal
                )

                heapq.heappush(
                    open_set,
                    (f_score, neighbor)
                )

    return None
