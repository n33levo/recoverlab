import numpy as np

from recoverlab.replay import surface


def test_surface_removes_internal_faces_without_removing_crack_faces():
    points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]
    vertices, faces = surface([{"points": points, "cells": [[0, 1, 2, 3], [0, 1, 2, 4]]}])
    assert len(faces) == 6
    assert not any(np.array_equal(face, [0, 1, 2]) for face in faces)
    assert len(vertices) == 5
    # Coincident vertices across different pieces must remain distinct after tearing.
    _, faces = surface(
        [
            {"points": points, "cells": [[0, 1, 2, 3]]},
            {"points": points, "cells": [[0, 1, 2, 4]]},
        ]
    )
    assert len(faces) == 8
